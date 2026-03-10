Provide a cli to manage a music library. 

It apply a K-mean algorithm to find cluster on your library and help you sort it.

## Setup

Install uv and run the following command

```
uv sync
```

## Basic usage of the cli

All your music must be in one folder referred to the environment variable: `ANALYZED_FOLDER`

You first need to run a feature extraction with:
```
python -m src/manage.py extract-feature
```

Then you need to normalize with some weight the feature with:
```
python -m src/manage.py setup-feature-weight
```
And then you can find the clusters and have a sort of your music lib with 
```
python -m src/manage.py find-cluster -n 10
python -m src/manage.py setup-folders
```
