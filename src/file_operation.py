import os
import shutil


def extract_file_in_one_folder(folder: str, target_folder: str):
    folder_content = os.listdir(folder)
    for item in folder_content:
        if os.path.isfile(os.path.join(folder, item)):
            if ".jpg" not in item:
                shutil.move(
                    os.path.join(folder, item), os.path.join(target_folder, item)
                )
        else:
            extract_file_in_one_folder(os.path.join(folder, item), target_folder)
            print(f"folder: {item} done")


def process_folder(folder: str, target_folder: str):
    extract_file_in_one_folder(folder, target_folder)
    shutil.rmtree(folder)
    os.makedirs(folder, exist_ok=True)
