# Extending repeated fragments after a neural proposal

Eight-row verification costs about 28 ms on the captured table
histories. Sixteen rows measured 40.99 ms in the wider numeric
trial. When the last five verified tokens plus all seven confident
neural predictions match an earlier fragment, try verifying its
next eight tokens in the same traversal. Allow one consistent
token substitution to handle a changed name. The target checks
every choice. Limit the search to this reply and decline numeric
fragments, where copying digits can displace a better forecast.

On the older Q8 replay an exploratory version saved five passes
on the five original code replies and one on three additional
replies. Four of the six pass savings were on the CSV parser.
The [six-bit trial](proposals/extensions.md#extend-a-repeated-fragment-after-a-confident-neural-draft)
confirmed the gain in native and HTTP comparisons. The
[combined build](comparison/integrated.md#combined-forecast-and-fallback-checks-at-bc68b54)
also passed the wider rollback, cancellation and reuse checks.
