# Data

The project uses the UCI **Default of Credit Card Clients** dataset:

https://archive.ics.uci.edu/dataset/350/defaultofcreditcardclients

Citation:

Yeh, I. (2009). *Default of Credit Card Clients* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C55S3H

UCI lists the dataset under a CC BY 4.0 licence. Preserve attribution and note any changes made to the data.

## Folder convention

- `raw/`: original downloaded files; do not edit them.
- `processed/`: cleaned or transformed files created by the project.

Raw and processed data files should remain out of Git unless there is a clear reason to version a small derived artifact. The code and documentation should explain how to obtain and reproduce the data preparation.
