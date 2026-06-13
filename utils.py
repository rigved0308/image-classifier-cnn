from PIL import Image


def save_uploaded_file(uploaded_file, path="temp_image.jpg"):
    img = Image.open(uploaded_file).convert("RGB")
    img.save(path)
    return path