#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>

#if defined(__AVX2__)
#include <immintrin.h>
#endif
#include <algorithm>
#include <type_traits>
#include <cmath>
#include <cstdint>
#include <future>
#include <stdexcept>
#include <tuple>
#include <vector>

namespace nb = nanobind;

namespace {
using Id = std::int32_t;
using Offset = std::int64_t;

template <class T, int N = 1>
using Array = nb::ndarray<nb::numpy, T, nb::ndim<N>, nb::c_contig, nb::device::cpu>;

template <class T, int N = 1>
Array<T, N> field(nb::handle owner, const char* name) {
    // Conversions would silently discard updates to a temporary array.
    return nb::cast<Array<T, N>>(owner.attr(name), false);
}

void require(bool ok, const char* message) {
    if (!ok) throw std::invalid_argument(message);
}

void check_ids(const Array<const Id>& ids, size_t limit) {
    for (size_t j = 0; j < ids.size(); ++j)
        require(size_t(ids(j)) < limit, "index outside factor table");
}

void check_history(const Array<const Offset>& ptr, const Array<const Id>& ids,
                   size_t users, size_t items) {
    require(ptr.size() == users + 1 && ptr(0) == 0 && size_t(ptr(users)) == ids.size(),
            "invalid history offsets");
    for (size_t u = 0; u < users; ++u)
        require(ptr(u) <= ptr(u + 1), "decreasing history offsets");
    check_ids(ids, items);
}

// Each distinct history item votes once. Allocate the exact number of
// nonzero bins before writing them in ascending cluster order.
nb::tuple cluster_counts(Array<const Offset> h, Array<const Id> items,
                         Array<const Id> labels, size_t clusters) {
    require(h.size() && h.size() - 1 <= INT32_MAX && clusters <= labels.size(), "invalid cluster dimensions");
    const size_t users = h.size() - 1;
    check_history(h, items, users, labels.size());
    check_ids(labels, clusters);
    auto empty = nb::module_::import_("numpy").attr("empty");
    auto offsets = empty(h.size(), "int64");
    auto ptr = nb::cast<Array<Offset>>(offsets, false);
    std::vector<Id> bins(clusters, -1);
    ptr(0) = 0;
    for (size_t u = 0; u < users; ++u) {
        require(h(u + 1) - h(u) <= INT32_MAX, "history count overflow");
        Offset length = 0;
        for (auto j = h(u); j < h(u + 1); ++j) {
            auto& last = bins[labels(items(j))];
            if (last != Id(u)) {
                last = Id(u);
                ++length;
            }
        }
        ptr(u + 1) = ptr(u) + length;
    }
    auto ids = empty(ptr(users), "int32"), counts = empty(ptr(users), "int32");
    auto group = nb::cast<Array<Id>>(ids, false), count = nb::cast<Array<Id>>(counts, false);
    std::fill(bins.begin(), bins.end(), 0);
    for (size_t u = 0; u < users; ++u) {
        if (ptr(u) == ptr(u + 1)) continue;
        for (auto j = h(u); j < h(u + 1); ++j) ++bins[labels(items(j))];
        auto out = ptr(u);
        for (size_t c = 0; c < clusters; ++c) {
            if (!bins[c]) continue;
            group(out) = Id(c);
            count(out++) = bins[c];
            bins[c] = 0;
        }
    }
    return nb::make_tuple(offsets, ids, counts);
}

// Two one-hot entries per selected rating. Do not retain copies of the ID columns.
nb::object pair_columns(Array<const Offset> rows, Array<const Id> users, Array<const Id> items,
                        Id n_users, Id n_items) {
    require(users.size() == items.size() && n_users > 0 && n_items > 0 &&
            Offset(n_users) + n_items <= INT32_MAX && rows.size() <= INT32_MAX / 2,
            "unsupported sparse design dimensions");
    auto result = nb::module_::import_("numpy").attr("empty")(2 * rows.size(), "int32");
    auto indices = nb::cast<Array<Id>>(result, false);
    {
        nb::gil_scoped_release release;
        for (size_t t = 0; t < rows.size(); ++t) {
            const size_t r = rows(t);
            require(r < users.size(), "invalid sparse design row");
            const auto u = users(r), i = items(r);
            require(u >= 0 && u < n_users && i >= 0 && i < n_items, "invalid sparse design ID");
            indices(2 * t) = u;
            indices(2 * t + 1) = n_users + i;
        }
    }
    return result;
}

// Stable counting sort by a dense user priority. Keep input order untouched
// for the next epoch's shuffle and for exact checkpoint replay.
nb::object group_order(Array<const Offset> order, Array<const Id> users, Array<const Offset> priority) {
    auto output = nb::module_::import_("numpy").attr("empty")(order.size(), "int64");
    auto rows = nb::cast<Array<Offset>>(output, false);
    std::vector<size_t> cursor(priority.size());
    for (size_t u = 0; u < priority.size(); ++u)
        require(size_t(priority(u)) < priority.size(), "invalid user priority");
    for (size_t t = 0; t < order.size(); ++t) {
        const size_t r = order(t);
        require(r < users.size(), "rating index out of bounds");
        const size_t u = users(r);
        require(u < priority.size(), "rating ID out of bounds");
        ++cursor[priority(u)];
    }
    size_t start = 0;
    for (auto& slot : cursor) {
        const auto count = slot;
        slot = start;
        start += count;
    }
    for (size_t t = 0; t < order.size(); ++t) {
        const auto r = order(t);
        rows(cursor[priority(users(r))]++) = r;
    }
    return output;
}

// Within one consecutive user run, every touched row follows the same
// affine map, with a row-specific integer multiplier on its translation.
// See docs/math/implicit-blocks.md.
struct ImplicitBlock {
    std::vector<double> sum, shift;
    double mass = 0, scale = 1;

    explicit ImplicitBlock(size_t k) : sum(k), shift(k) {}

    void reset() {
        std::fill(sum.begin(), sum.end(), 0);
        std::fill(shift.begin(), shift.end(), 0);
        mass = 0;
        scale = 1;
    }

    template <class T>
    void include(const T* row, double m) {
        mass += m * m;
        for (size_t d = 0; d < sum.size(); ++d) sum[d] += m * row[d];
    }

    template <class T>
    void advance(const T* direction, double weight, double decay) {
        scale *= decay;
        for (size_t d = 0; d < sum.size(); ++d) {
            const double change = weight * direction[d];
            sum[d] = decay * sum[d] + mass * change;
            shift[d] = decay * shift[d] + change;
        }
    }

    template <class T>
    void flush(T* row, double m) const {
        for (size_t d = 0; d < sum.size(); ++d) row[d] = scale * row[d] + m * shift[d];
    }
};

template <class T>
auto user_fields(nb::handle model, const Array<T, 2>& p) {
    auto history = model.attr("user_histories");
    auto groups = model.attr("user_cluster_histories");
    auto h = field<const Offset>(history, "indptr");
    auto j = field<const Id>(history, "item_indices");
    auto norm = field<const T>(history, "norms");
    auto g = field<const Offset>(groups, "indptr");
    auto c = field<const Id>(groups, "cluster_ids");
    auto count = field<const Id>(groups, "counts");
    auto uc = field<const Id>(model, "user_clusters");
    auto pc = field<T, 2>(model, "user_cluster_factors");
    auto y = field<T, 2>(model, "implicit_factors"), yc = field<T, 2>(model, "implicit_cluster_factors");
    const auto k = p.shape(1);
    require(k && pc.shape(1) == k && y.shape(1) == k && yc.shape(1) == k, "inconsistent factor dimensions");
    require(p.shape(0) == uc.size() && norm.size() == uc.size() && count.size() == c.size(),
            "inconsistent model dimensions");
    check_history(h, j, uc.size(), y.shape(0));
    check_history(g, c, uc.size(), yc.shape(0));
    check_ids(uc, pc.shape(0));
    return std::tuple{h, j, norm, g, c, count, uc, pc, y, yc};
}

// The caller owns the first range. Futures join on unwinding, including launch failure.
template <class Process>
void parallel_rows(size_t n, size_t threads, Process process) {
    require(threads >= 1 && threads <= 20, "expected 1 to 20 inference threads");
    threads = std::min(n, threads);
    if (threads <= 1) return process(0, n);
    auto boundary = [=](size_t j) { return j * (n / threads) + std::min(j, n % threads); };
    std::vector<std::future<void>> jobs;
    jobs.reserve(threads - 1);
    for (size_t j = 1; j < threads; ++j)
        jobs.push_back(std::async(std::launch::async, process, boundary(j), boundary(j + 1)));
    process(0, boundary(1));
    for (auto& job : jobs) job.get();
}

// Match the reference's separate double reductions, including their row order.
template <class T>
nb::object contexts(nb::handle model, Array<const T, 2> p, size_t threads) {
    auto [h, j, norm, g, c, count, uc, pc, y, yc] = user_fields(model, p);
    const auto k = p.shape(1);
    const double a = nb::cast<double>(model.attr("config").attr("alpha")), b = 1 - a;
    auto output = nb::module_::import_("numpy").attr("empty")(nb::make_tuple(uc.size(), k), "float64");
    auto z = nb::cast<Array<double, 2>>(output, false);
    {
        nb::gil_scoped_release release;
        parallel_rows(uc.size(), threads, [&](size_t begin, size_t end) {
            std::vector<double> items(k), groups(k);
            for (size_t u = begin; u < end; ++u) {
                std::fill(items.begin(), items.end(), 0);
                std::fill(groups.begin(), groups.end(), 0);
                for (Offset m = h(u); m < h(u + 1); ++m)
                    for (size_t d = 0; d < k; ++d) items[d] += y(j(m), d);
                for (Offset m = g(u); m < g(u + 1); ++m)
                    for (size_t d = 0; d < k; ++d) groups[d] += double(count(m)) * yc(c(m), d);
                const double n = norm(u);
                for (size_t d = 0; d < k; ++d) {
                    double value = b * p(u, d) + a * pc(uc(u), d);
                    if (h(u) != h(u + 1)) value += (n * b) * items[d];
                    if (g(u) != g(u + 1)) value += (n * a) * groups[d];
                    z(u, d) = value;
                }
            }
        });
    }
    return output;
}

// Reproduce the contiguous double reduction without materializing either gather.
double segment_dot(const double* x, const double* y, size_t k) {
    double lanes[8];
    for (size_t j = 0; j < 8; ++j) lanes[j] = x[j] * y[j];
    for (size_t d = 8; d < k; d += 8)
        for (size_t j = 0; j < 8; ++j) lanes[j] += x[d + j] * y[d + j];
    return ((lanes[0] + lanes[1]) + (lanes[2] + lanes[3])) +
           ((lanes[4] + lanes[5]) + (lanes[6] + lanes[7]));
}

template <class T>
nb::object score_pairs(Array<const Id> users, Array<const Id> items, double mean,
                       Array<const T> bu, Array<const T> bi,
                       Array<const double, 2> z, Array<const double, 2> v, size_t threads) {
    const auto k = z.shape(1);
    require(k > 0 && k <= 256 && k % 8 == 0 && v.shape(1) == k, "unsupported pair dimensions");
    require(users.size() == items.size() && z.shape(0) == bu.size() && v.shape(0) == bi.size(),
            "inconsistent pair tables");
    auto result = nb::module_::import_("numpy").attr("empty")(users.size(), "float64");
    auto scores = nb::cast<Array<double>>(result, false);
    const auto split = k <= 128 ? k : k / 16 * 8;
    {
        nb::gil_scoped_release release;
        parallel_rows(users.size(), threads, [&](size_t begin, size_t end) {
            for (size_t r = begin; r < end; ++r) {
                const size_t u = users(r), i = items(r);
                require(u < bu.size() && i < bi.size(), "pair index outside table");
                const double *x = &z(u, 0), *y = &v(i, 0);
                double dot = segment_dot(x, y, split);
                if (split < k) dot += segment_dot(x + split, y + split, k - split);
                scores(r) = mean + bu(u) + bi(i) + dot;
            }
        });
    }
    return result;
}

// One rating at a time. Both mixed vectors are snapshots of the pre-update state.
template <class T, bool blocked = false>
void epoch(nb::handle model, Array<const Offset> order, Array<const Id> users,
           Array<const Id> items, Array<const T> ratings, size_t epoch_index) {
    auto p = field<T, 2>(model, "user_factors");
    auto [h, j, norm, g, c, count, uc, pc, y, yc] = user_fields(model, p);
    auto ic = field<const Id>(model, "item_clusters");
    auto bu = field<T>(model, "user_bias"), bi = field<T>(model, "item_bias");
    auto q = field<T, 2>(model, "item_factors"), qc = field<T, 2>(model, "item_cluster_factors");
    const auto k = p.shape(1);
    require(q.shape(1) == k && qc.shape(1) == k, "inconsistent factor dimensions");
    require(bu.size() == uc.size() && q.shape(0) == ic.size() && bi.size() == ic.size() &&
            y.shape(0) == ic.size() && qc.shape(0) == yc.shape(0), "inconsistent model dimensions");
    require(users.size() == ratings.size() && items.size() == ratings.size(), "inconsistent ratings");
    check_ids(ic, qc.shape(0));

    auto config = model.attr("config");
    auto get = [&](const char* key) { return nb::cast<double>(config.attr(key)); };
    const double mean = nb::cast<double>(model.attr("global_mean"));
    const double a = get("alpha"), b = 1 - a;
    const double lr = get("learning_rate") * std::pow(get("rate_decay"), epoch_index);
    require(lr > 0 && std::isfinite(lr), "invalid epoch learning rate");
    const double lb = get("lambda_b"), lp = get("lambda_p"), lq = get("lambda_q"), ly = get("lambda_y");
    const double lpc = get("lambda_pC"), lqc = get("lambda_qC"), lyc = get("lambda_yC");

    nb::gil_scoped_release release;
    std::vector<T> z(k), v(k);
    // Widen four independent coordinates, rounding back to T at exactly the scalar boundaries.
    std::vector<double> step(blocked ? 0 : k);
    ImplicitBlock individual(blocked ? k : 0), clustered(blocked ? k : 0);
    auto add = [&](const T* row, double weight) {
        size_t d = 0;
#if defined(__AVX2__)
        if constexpr (std::is_same_v<T, float>) {
            auto w = _mm256_set1_pd(weight);
            for (; d + 4 <= k; d += 4) {
                auto src = _mm256_cvtps_pd(_mm_loadu_ps(row + d));
                auto acc = _mm256_cvtps_pd(_mm_loadu_ps(z.data() + d));
                _mm_storeu_ps(z.data() + d, _mm256_cvtpd_ps(_mm256_add_pd(acc, _mm256_mul_pd(w, src))));
            }
        }
#endif
        for (; d < k; ++d) z[d] += weight * row[d];
    };
    auto update = [&](T* row, const T* direction, double scale, double penalty) {
        for (size_t d = 0; d < k; ++d)
            row[d] += lr * (scale * direction[d] - penalty * row[d]);
    };

    size_t end = 0;
    for (size_t t = 0; t < order.size(); ++t) {
        const size_t r = order(t);
        require(r < ratings.size(), "rating index out of bounds");
        const size_t u = users(r), i = items(r);
        require(u < uc.size() && i < ic.size(), "rating ID out of bounds");
        const size_t x = uc(u), w = ic(i);
        const double n = norm(u);
        for (size_t d = 0; d < k; ++d) {
            v[d] = b * q(i, d) + a * qc(w, d);
            z[d] = b * p(u, d) + a * pc(x, d);
        }
        if constexpr (blocked) {
            if (t == end) {
                ++end;
                while (end < order.size() && size_t(order(end)) < ratings.size() &&
                       size_t(users(order(end))) == u) ++end;
                individual.reset();
                clustered.reset();
                for (Offset m = h(u); m < h(u + 1); ++m) individual.include(&y(j(m), 0), 1);
                for (Offset m = g(u); m < g(u + 1); ++m) clustered.include(&yc(c(m), 0), count(m));
            }
            for (size_t d = 0; d < k; ++d)
                z[d] += n * (b * individual.sum[d] + a * clustered.sum[d]);
        } else {
            for (Offset m = h(u); m < h(u + 1); ++m) add(&y(j(m), 0), n * b);
            for (Offset m = g(u); m < g(u + 1); ++m) add(&yc(c(m), 0), n * a * count(m));
        }

        double prediction = mean + bu(u) + bi(i);
        for (size_t d = 0; d < k; ++d) prediction += v[d] * z[d];
        const double e = ratings(r) - prediction;
        if (!std::isfinite(e)) throw std::domain_error("non-finite training residual");
        bu(u) += lr * (e - lb * bu(u));
        bi(i) += lr * (e - lb * bi(i));
        update(&p(u, 0), v.data(), e * b, lp);
        update(&pc(x, 0), v.data(), e * a, lpc);
        update(&q(i, 0), z.data(), e * b, lq);
        update(&qc(w, 0), z.data(), e * a, lqc);
        if constexpr (blocked) {
            individual.advance(v.data(), lr * e * n * b, 1 - lr * ly);
            clustered.advance(v.data(), lr * e * n * a, 1 - lr * lyc);
            if (t + 1 == end) {
                for (Offset m = h(u); m < h(u + 1); ++m) individual.flush(&y(j(m), 0), 1);
                for (Offset m = g(u); m < g(u + 1); ++m) clustered.flush(&yc(c(m), 0), count(m));
            }
            continue;
        }
        // The data gradient is identical for every distinct item in this history.
        for (size_t d = 0; d < k; ++d) step[d] = (e * n * b) * v[d];
        for (Offset m = h(u); m < h(u + 1); ++m) {
            T* row = &y(j(m), 0);
            size_t d = 0;
#if defined(__AVX2__)
            if constexpr (std::is_same_v<T, float>) {
                auto rate = _mm256_set1_pd(lr), reg = _mm256_set1_pd(ly);
                for (; d + 4 <= k; d += 4) {
                    auto x = _mm256_cvtps_pd(_mm_loadu_ps(row + d));
                    auto grad = _mm256_sub_pd(_mm256_loadu_pd(step.data() + d), _mm256_mul_pd(reg, x));
                    _mm_storeu_ps(row + d, _mm256_cvtpd_ps(_mm256_add_pd(x, _mm256_mul_pd(rate, grad))));
                }
            }
#endif
            for (; d < k; ++d) row[d] += lr * (step[d] - ly * row[d]);
        }
        for (Offset m = g(u); m < g(u + 1); ++m)
            update(&yc(c(m), 0), v.data(), e * n * a * count(m), lyc);
    }
}
} // namespace

NB_MODULE(_native, m) {
    auto bind_scores = [&](auto fn) {
        m.def("score_pairs", fn, nb::arg("users").noconvert(), nb::arg("items").noconvert(),
              nb::arg("mean"), nb::arg("user_bias").noconvert(), nb::arg("item_bias").noconvert(),
              nb::arg("contexts").noconvert(), nb::arg("factors").noconvert(), nb::arg("threads") = 1);
    };
    bind_scores(&score_pairs<float>);
    bind_scores(&score_pairs<double>);
    m.def("contexts", &contexts<float>, nb::arg("model"), nb::arg("user_factors").noconvert(),
          nb::arg("threads") = 1);
    m.def("contexts", &contexts<double>, nb::arg("model"), nb::arg("user_factors").noconvert(),
          nb::arg("threads") = 1);
    m.def("cluster_counts", &cluster_counts, nb::arg("indptr").noconvert(), nb::arg("items").noconvert(),
          nb::arg("labels").noconvert(), nb::arg("clusters"));
    m.def("pair_columns", &pair_columns, nb::arg("rows").noconvert(), nb::arg("users").noconvert(),
          nb::arg("items").noconvert(), nb::arg("n_users"), nb::arg("n_items"));
    m.def("group_order", &group_order, nb::arg("order").noconvert(), nb::arg("users").noconvert(),
          nb::arg("priority").noconvert());
    auto bind = [&](const char* name, auto fn) {
        m.def(name, fn, nb::arg("model"), nb::arg("order").noconvert(),
              nb::arg("users").noconvert(), nb::arg("items").noconvert(), nb::arg("ratings").noconvert(),
              nb::arg("epoch_index") = 0);
    };
    bind("epoch", &epoch<float>);
    bind("epoch", &epoch<double>);
    bind("block_epoch", &epoch<float, true>);
    bind("block_epoch", &epoch<double, true>);
}
