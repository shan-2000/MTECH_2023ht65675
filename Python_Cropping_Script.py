import os
import pandas as pd
from PIL import Image

df = pd.read_csv('train/_annotations.csv')
img_folder = 'train'
output_folder = 'cropped_dataset'

for idx, row in df.iterrows():
    img_path = os.path.join(img_folder, row['filename'])
    image = Image.open(img_path)
    crop = image.crop((row['xmin'], row['ymin'], row['xmax'], row['ymax']))
    class_out_dir = os.path.join(output_folder, row['class'])
    os.makedirs(class_out_dir, exist_ok=True)
    crop.save(os.path.join(class_out_dir, f'{idx}_{row["filename"]}'))
