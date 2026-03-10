import csv
import os

import click
import pandas as pd
from tqdm import tqdm

from clustering import (
    display_cluster,
    find_cluster,
    setup_feature_weight,
    setup_folders,
)
from feature_extract import extract_feature, load_extract
from file_operation import process_folder


@click.group()
def cli():
    """Move and sort music"""
    pass


@cli.command("move")
@click.option("-f", "--folders", multiple=True, type=str)
def move(folders: list[str]):
    """
    Move file from the download source to a given folder.
    Example of usage:

        ANALYZED_FOLDER="my_folder" python -m src/manage.py move -f folder_1 -f folder_2

    Be carefull it will delete the empty folders at the end of the operation
    """

    analyzed_folder = os.getenv("ANALYZED_FOLDER")

    click.echo(f"Folders to move: {folders}")
    for folder in folders:
        process_folder(folder, analyzed_folder)


@cli.command("extract-feature")
def extract_feature_command():
    """
    Extract the features and save them in data/music_features.csv
    The feature extracted are:
        - tempo
        - RMS
        - Spectral Centroid mean
        - Mean onset strengh (represents kick importance)
        - Std onset strengh (represents beat regularity)
        - mfcc coefficient
        - chroma stft
        - harmonic ratio
    Example of usage:
        ANALYZED_FOLDER="my_folder" python -m src/manage.py extract-feature
    """
    analyzed_folder = os.getenv("ANALYZED_FOLDER")
    music_paths = os.listdir(analyzed_folder)
    files_unprocessable = []

    # Fixed columns
    mfcc_cols = [f"mfcc_{i}" for i in range(1, 9)]
    chroma_cols = [f"chroma_{i}" for i in range(1, 13)]
    cols = (
        [
            "file_name",
            "tempo",
            "rms",
            "spectral_centroid",
            "beat_strength",
            "beat_regularity",
            "harmonic_ratio",
        ]
        + mfcc_cols
        + chroma_cols
    )

    # open csv
    with open("music_features.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=cols)
        writer.writeheader()

        print("Feature extraction.")
        for music_path in tqdm(music_paths, desc="Processing music", unit="file"):
            full_path = os.path.join(analyzed_folder, music_path)
            try:
                y, sr = load_extract(full_path)
            except Exception:
                files_unprocessable.append(music_path)
                continue

            features = extract_feature(y, sr)
            (
                tempo,
                rms,
                centroid,
                mfcc_mean,
                beat_strength,
                beat_regularity,
                chroma_mean,
                harmonic_ratio,
            ) = features

            feature_dict = {
                "file_name": music_path,
                "tempo": tempo,
                "rms": rms,
                "spectral_centroid": centroid,
                "beat_strength": beat_strength,
                "beat_regularity": beat_regularity,
                "harmonic_ratio": harmonic_ratio,
            }

            feature_dict.update(
                {f"mfcc_{i + 1}": val for i, val in enumerate(mfcc_mean)}
            )
            feature_dict.update(
                {f"chroma_{i + 1}": val for i, val in enumerate(chroma_mean)}
            )

            writer.writerow(feature_dict)

    if files_unprocessable:
        print("Unprocessable files :", files_unprocessable)
    print("Extraction done ! Saved as 'music_features.csv'.")


@cli.command("find-cluster")
@click.option(
    "-n",
    "--name",
    type=str,
    required=True,
    help="name of the file",
    default="processed_music_features.csv",
)
@click.option(
    "--folder", type=str, required=True, help="path of the data folder", default="data"
)
@click.option("-c", "--cluster-number", type=int, help="Number of cluster you want")
def find_cluster_command(folder: str, file: str, cluster_number: int):
    """
    Apply a K-means on the csv of feature you want.
    It store the clusters and the cluster centers in two csv in the folder you give as argument
    (default value are set)
    Example of usage:
        python -m src/manage.py find-cluster -n 10
    """
    find_cluster(cluster_number, file, folder)


@cli.command("setup-folders")
@click.option(
    "-f",
    "--folder",
    type=str,
    required=True,
    default="data",
    help="path of the data folder",
)
def setup_folders_command(folder: str):
    """
    Create a folder "music_lib" with all you clusters defined as txt files. Don't move your file for real
    Example of usage:
        python -m src/manage.py setup-folders
    """
    setup_folders(folder)


@cli.command("setup-feature-weight")
@click.option(
    "-f",
    "--folder",
    type=str,
    required=True,
    default="data",
    help="path of the data folder",
)
def setup_feature_weight_command(folder: str):
    """
    Create a new csv with weighted music feature. Some features are in more than one dimension so we need to
    setup weight to normalize every feature
    Example of usage:
        python -m src/manage.py setup-feature-weight
    """
    setup_feature_weight(folder)


@cli.command("display-clusters")
@click.option(
    "-f",
    "--folder",
    type=str,
    required=True,
    default="data",
    help="path of the folder csv",
)
def display_cluster_command(folder: str):
    """
    Display a visualisation of every clusters on a chart.
    Example of usage:
        python -m src/manage.py display-clusters
    """
    display_cluster(folder)


if __name__ == "__main__":
    cli()
