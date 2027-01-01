# Selecting a release near 100 million ratings

The [study](scaling-study.md#partitions-and-freeze) needs real
explicit scores, identifiable pairs within the release, permission
for the intended use and a feasible run under the resource limits.
Use a separate protocol for a new domain or response scale.

## Access, permissions and feedback type

No additional release is admitted yet. The [Goodreads source](https://cseweb.ucsd.edu/~jmcauley/datasets/goodreads.html)
reports 104,551,549 ratings and restricts use to academic work.
The [Letterboxd compilation](https://huggingface.co/datasets/titouann/letterboxd-140M-movies-ratings-2026#terms-of-use)
reports 145,446,611 ratings. Its publisher flags restrictions on collection
and redistribution and limits the license to its own contribution.
Neither source was downloaded. Eligibility must be established before
running a study on either. Concatenating overlapping MovieLens releases
would duplicate observations and cannot supply an independent 100M test.

The [2014 Amazon release](https://mcauleylab.ucsd.edu/public_datasets/data/amazon/datasets.html)
reports 142.8 million raw reviews but 82.68 million after removing
duplicate items. Large files require a request. The [2018 release](https://cseweb.ucsd.edu/~jmcauley/datasets/amazon_v2/index.html)
offers a ratings-only file for 233.1 million reviews. The release page
did not establish permission for the intended public project. Neither
release was downloaded or used.

The [2023 Amazon release](https://amazon-reviews-2023.github.io/main.html)
also contains explicit ratings. In the [publisher's response on
licensing](https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/discussions/1)
the lab says it cannot grant a dataset license. Its response to a
separate thesis request does not establish permission for this project.
[MovieLens 1B](https://grouplens.org/datasets/movielens/movielens-1b/)
is a synthetic expansion of 20M and would only support a load test.
Neither dataset was downloaded.

[Yambda-5B](https://huggingface.co/datasets/yandex/yambda) lists
89,334,605 likes and 11,579,143 dislikes. The publisher marks the
[release](https://huggingface.co/datasets/yandex/yambda/blob/4dcfdd370180347ac75f6ece07d76cac196e3da4/LICENSE)
Apache 2.0. The [four flat feedback files](https://huggingface.co/datasets/yandex/yambda/tree/4dcfdd370180347ac75f6ece07d76cac196e3da4/flat/5b)
including reversals total 1,114,771,813 bytes at this revision.
The sum of 100,913,748 positive and negative actions counts events.
It cannot establish the number of distinct rated pairs. Listens,
unlikes and undislikes cannot be counted as additional ratings.
The source describes binary music feedback. Any use would require
a separate domain protocol, including how to handle repeated actions,
reversals and ties in five-second timestamp bins. No Yambda data
entered the MovieLens comparison.

[KONECT's Yahoo Music listing](https://konect.unamur.be/networks/yahoo-song/)
describes 256,804,235 ratings on a 0–100 scale. The listing gives a
download and citations. We could not verify terms for the intended
use from that page. No ratings were downloaded.

## Entries that cannot be counted as ratings

The [2020 MyAnimeList collection](https://www.kaggle.com/datasets/hernan4444/anime-recommendation-database-2020)
includes 109 million list entries. Zero means no score was assigned.
The publisher reports 57 million nonzero scores on completed titles.
That subset excludes other watch states, so neither count establishes
100 million observed ratings.

The [NEXT caption contest archive](https://github.com/nextml/caption-contest-data-api/blob/9e38b2b73a4541dd26111e05b90bcca6bdcae008/README.md)
reports over 89 million responses through contest 652. IDs identify
visits. The [response directory](https://github.com/nextml/caption-contest-data-api/tree/9e38b2b73a4541dd26111e05b90bcca6bdcae008/contests/responses)
lists 87 archives for 81 contests, ending at 586. The
[backend changed at 587](https://github.com/nextml/caption-contest-data-api/blob/9e38b2b73a4541dd26111e05b90bcca6bdcae008/contests/README.md#backend-system-change).
Later caption summaries cannot recover individual ratings.

For the 75 matching contest IDs the [public dashboards](https://nextml.github.io/caption-contest-data/)
report 26,313,839 votes. The [contest notes](https://github.com/nextml/caption-contest-data-api/tree/9e38b2b73a4541dd26111e05b90bcca6bdcae008/contests/info)
for 497, 499, 505, 507, 508 and 509 list another 591,995 responses
excluding pairwise comparisons. The sum is an inventory estimate.
It does not verify usable rows or unique visit–caption pairs.
No response archive was downloaded.

## Estimating the number of T-ECD reviews

[T-ECD](https://huggingface.co/datasets/t-tech/T-ECD/tree/79bcf78cd4699267f561ad3fd51fe7b52af53083/dataset/full/reviews)
has 1,309 daily review files totaling 10,994,518,759 bytes. Its
[overall event count](https://huggingface.co/datasets/t-tech/T-ECD/blob/79bcf78cd4699267f561ad3fd51fe7b52af53083/README.md)
includes transactions and other activity. Only the review files
were considered. Read the Parquet trailer and metadata via HTTP
byte ranges, without loading any user records.

Sort by (file bytes, path), then form twelve strata with zero-based
boundaries floor(1309 h / 12) for h = 0,…,12. In order, use a single
Python 3.10 `random.Random(619)` instance to draw three indices per
stratum with `sample(range(start, stop), 3)`. The [sample](tecd-review-footers.csv)
records physical row counts. Every sampled schema contained user,
brand and rating fields.

For stratum size N, sample mean m and sample variance s², add Nm
to the estimated total and N²(1 − 3/N)s²/3 to its estimated variance.
Each file has inclusion probability 3/N. The variance uses the
finite-population correction for independent within-stratum sampling
without replacement. For counts x, y, z, recompute s² separately as
((x − y)² + (x − z)² + (y − z)²) / 6.

The 36 files contained 1,263,751 rows by metadata. The estimated
total was **45.98 million review rows** with an estimated design
standard error of **2.00 million**. The second calculation used
exact fractions and gave the same estimate and variance to relative
tolerance 1e−13. This is a planning estimate, not a census or a
count of usable distinct user–brand pairs. We did not pursue a
full download for the 100M study.
