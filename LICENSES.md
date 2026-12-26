# Licences and what they permit

## LABR: Arabic book reviews

Source: the LABR repository (github.com/mohamedadaly/LABR), 63,000 Goodreads book reviews
collected in 2013. The repository itself is published under GPL-2.0. The review text was
harvested from Goodreads and Goodreads' own terms govern the text, not the repository's code
licence.

Honest reading: the code licence is clear, the text provenance is a research-use argument and
not a commercial clearance. Anything shipped commercially should replace this half of the
dataset with reviews the operator owns or has licensed.

## Amazon Reviews Multi: English reviews

Source: the Amazon Reviews Multi corpus, English split, as republished on the Hugging Face Hub
as `SetFit/amazon_reviews_multi_en`. The dataset card carries no explicit licence field, which
is itself the finding: it is a research corpus of Amazon product reviews, redistributed for
research use, and it should be treated the same way as LABR, as research use rather than a
commercial clearance.

## Model

The CPU classifier uses TF-IDF plus logistic regression. The Colab notebook uses a
pre-trained multilingual model. Check the model's licence before reuse.

## What is not committed

No API tokens, no passwords, no personal data. The review text itself is public review text;
LABR's user and book identifiers are dropped at load time, and the Amazon rows carry only the
text and the star rating.
