from PIL import Image
import numpy as np
from scipy import ndimage


def segment_food(image_path):
    image = Image.open(image_path).convert("RGB")  # read image
    image = image.resize((224, 224))  # resize image

    hsv = image.convert("HSV")  # convert image to HSV
    hsv_array = np.array(hsv, dtype=np.uint8)

    lower = np.array([0, 30, 30], dtype=np.uint8)
    upper = np.array([255, 255, 255], dtype=np.uint8)

    mask = (
        (hsv_array[..., 0] >= lower[0]) & (hsv_array[..., 0] <= upper[0]) &
        (hsv_array[..., 1] >= lower[1]) & (hsv_array[..., 1] <= upper[1]) &
        (hsv_array[..., 2] >= lower[2]) & (hsv_array[..., 2] <= upper[2])
    )

    structure = np.ones((5, 5), dtype=bool)
    mask = ndimage.binary_closing(mask, structure=structure)
    mask = ndimage.binary_opening(mask, structure=structure)
    mask = (mask.astype(np.uint8) * 255)

    return np.array(image), mask