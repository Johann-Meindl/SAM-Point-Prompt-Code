#This code was created with the assistance of OpenAI’s ChatGPT.

import torch
import matplotlib
matplotlib.use('Qt5Agg')  # Must be set BEFORE importing pyplot!

import matplotlib.pyplot as plt
import numpy as np
import rasterio
import cv2
import os
import sys

# === Initialize SAM ===
sys.path.append("path/to/segment-anything")
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
from segment_anything import SamPredictor, sam_model_registry

print("📦 Loading SAM model...")

device = "cuda" if torch.cuda.is_available() else "cpu"
sam = sam_model_registry["vit_h"](checkpoint="path/to/sam_vit_h_4b8939.pth").to(device)
print("📡 SAM is running on:", device)
predictor = SamPredictor(sam)

# === Load image ===
print("🖼️ Loading satellite image...")
image_path = "path/to/your_image.tif"
with rasterio.open(image_path) as src:
    image = np.stack([src.read(4), src.read(3), src.read(2)], axis=-1)

# === Contrast and gamma ===
def stretch_contrast_percentile(image, low=1, high=99):
    stretched = np.zeros_like(image, dtype=np.uint8)
    for i in range(3):
        band = image[..., i].astype(np.float32)
        p_low = np.percentile(band, low)
        p_high = np.percentile(band, high)
        if p_high - p_low < 1:
            stretched[..., i] = np.clip(band, 0, 255).astype(np.uint8)
        else:
            norm = (band - p_low) / (p_high - p_low)
            stretched[..., i] = (np.clip(norm, 0, 1) * 255).astype(np.uint8)
    return stretched

def adjust_gamma(image, gamma=1.1):
    invGamma = 1.0 / gamma
    table = np.array([(i / 255.0) ** invGamma * 255 for i in range(256)]).astype("uint8")
    return cv2.LUT(image, table)

print("🎨 Adjusting contrast & gamma...")
image = stretch_contrast_percentile(image)
image = adjust_gamma(image)

# === Pass image to SAM ===
print("📤 Passing image to SAM...")
predictor.set_image(image)

# === Positive points ===
print("🖱️ Positive points – Right-click or Enter = finish")
plt.figure(figsize=(12, 12))
plt.imshow(image)
plt.title("Click on buildings. Right-click or Enter = finish.")
plt.draw()
plt.pause(0.1)
points = plt.ginput(n=-1, timeout=0)
plt.close()

if len(points) == 0:
    print("⚠️ No points selected – aborting.")
    exit()

input_point = np.array([[int(x), int(y)] for x, y in points])
input_label = np.ones(len(input_point), dtype=int)

print(f"📌 {len(input_point)} positive points")
print("🧠 Initial segmentation...")

masks, scores, logits = predictor.predict(
    point_coords=input_point,
    point_labels=input_label,
    multimask_output=True
)

best_index = np.argmax(scores)
mask_input = logits[best_index]

# === Negative points ===
print("🖱️ Now negative points (exclusions). Right-click or Enter = finish.")
plt.figure(figsize=(12, 12))
plt.imshow(image)
plt.title("Click on areas to exclude. Right-click or Enter = finish.")
plt.draw()
plt.pause(0.1)
neg_points = plt.ginput(n=-1, timeout=0)
plt.close()

if len(neg_points) > 0:
    neg_array = np.array([[int(x), int(y)] for x, y in neg_points])
    neg_labels = np.zeros(len(neg_array), dtype=int)
    input_point = np.concatenate((input_point, neg_array), axis=0)
    input_label = np.concatenate((input_label, neg_labels), axis=0)
    print(f"➕ Added {len(neg_array)} negative points")

# === Final SAM run with all points ===
print("🔁 Refining segmentation...")
masks, scores, logits = predictor.predict(
    point_coords=input_point,
    point_labels=input_label,
    mask_input=mask_input[None, :, :],
    multimask_output=True
)

# === Polygonize & export ALL three masks as shapefiles ===
import shapely.geometry
import fiona
import rasterio.features

def mask_to_polygons(mask, transform):
    shapes = rasterio.features.shapes(mask.astype(np.uint8), mask=None, transform=transform)
    polygons = []
    for shape, value in shapes:
        if value == 1:
            polygons.append(shapely.geometry.shape(shape))
    return polygons

with rasterio.open(image_path) as src:
    transform = src.transform
    crs = src.crs

    # Save polygons
    schema_poly = {
        'geometry': 'Polygon',
        'properties': {'id': 'int', 'score': 'float'},
    }

    for idx, (mask, score) in enumerate(zip(masks, scores)):
        shapefile_path = f"path/to/output/mask_{idx + 1}.shp"
        with fiona.open(shapefile_path, 'w', driver='ESRI Shapefile', crs=crs, schema=schema_poly) as shp:
            polygons = mask_to_polygons(mask, transform)
            for j, polygon in enumerate(polygons):
                shp.write({
                    'geometry': shapely.geometry.mapping(polygon),
                    'properties': {'id': j, 'score': float(score)},
                })
        print(f"✅ Mask {idx + 1} saved as shapefile: {shapefile_path}")

    # Save points
    schema_points = {
        'geometry': 'Point',
        'properties': {'id': 'int', 'type': 'int'},  # type: 1=positive, 0=negative
    }

    def pixel_to_world(x, y, transform):
        return transform * (x, y)

    # Positive points
    point_shp_pos = "path/to/output/positive_points.shp"
    with fiona.open(point_shp_pos, 'w', driver='ESRI Shapefile', crs=crs, schema=schema_points) as shp:
        for i, (x, y) in enumerate(input_point[input_label == 1]):
            wx, wy = pixel_to_world(x, y, transform)
            shp.write({
                'geometry': shapely.geometry.mapping(shapely.geometry.Point(wx, wy)),
                'properties': {'id': i, 'type': 1},
            })
    print(f"✅ Positive points saved as shapefile: {point_shp_pos}")

    # Negative points (if any)
    if np.any(input_label == 0):
        point_shp_neg = "path/to/output/negative_points.shp"
        with fiona.open(point_shp_neg, 'w', driver='ESRI Shapefile', crs=crs, schema=schema_points) as shp:
            for i, (x, y) in enumerate(input_point[input_label == 0]):
                wx, wy = pixel_to_world(x, y, transform)
                shp.write({
                    'geometry': shapely.geometry.mapping(shapely.geometry.Point(wx, wy)),
                    'properties': {'id': i, 'type': 0},
                })
        print(f"✅ Negative points saved as shapefile: {point_shp_neg}")
