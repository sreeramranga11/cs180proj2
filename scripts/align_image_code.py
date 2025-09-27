import math
import numpy as np
import matplotlib.pyplot as plt
import skimage.transform as sktr
from skimage.transform import resize


def _rescale(img, scale):
    """Resize while keeping color channels intact regardless of skimage version."""
    try:
        return sktr.rescale(img, scale, channel_axis=-1, preserve_range=True, anti_aliasing=True)
    except TypeError:
        try:
            return sktr.rescale(img, scale, preserve_range=True, anti_aliasing=True, multichannel=True)
        except TypeError:
            if img.ndim == 3 and img.shape[2] > 1:
                channels = [sktr.rescale(img[..., c], scale, preserve_range=True, anti_aliasing=True) for c in range(img.shape[2])]
                return np.stack(channels, axis=-1)
            return sktr.rescale(img, scale, preserve_range=True, anti_aliasing=True)


def _rotate(img, angle_deg):
    """Rotate an image without losing channels, handling older APIs as well."""
    try:
        return sktr.rotate(img, angle_deg, resize=False, preserve_range=True, channel_axis=-1)
    except TypeError:
        try:
            return sktr.rotate(img, angle_deg, resize=False, preserve_range=True, multichannel=True)
        except TypeError:
            if img.ndim == 3 and img.shape[2] > 1:
                channels = [sktr.rotate(img[..., c], angle_deg, resize=False, preserve_range=True) for c in range(img.shape[2])]
                return np.stack(channels, axis=-1)
            return sktr.rotate(img, angle_deg, resize=False, preserve_range=True)



def get_points(im1, im2):
    """Ask the user for the two reference segments used in the starter code."""
    print('Please select 2 points in each image for alignment.')
    plt.imshow(im1)
    p1, p2 = plt.ginput(2)
    plt.close()
    plt.imshow(im2)
    p3, p4 = plt.ginput(2)
    plt.close()
    return (p1, p2, p3, p4)

def recenter(im, r, c):
    """Pad the image so the chosen center lands in the middle."""
    R, C, _ = im.shape
    rpad = (int) (np.abs(2*r+1 - R))
    cpad = (int) (np.abs(2*c+1 - C))
    return np.pad(
        im, [(0 if r > (R-1)/2 else rpad, 0 if r < (R-1)/2 else rpad),
             (0 if c > (C-1)/2 else cpad, 0 if c < (C-1)/2 else cpad),
             (0, 0)], 'constant')

def find_centers(p1, p2):
    cx = np.round(np.mean([p1[0], p2[0]]))
    cy = np.round(np.mean([p1[1], p2[1]]))
    return cx, cy

def align_image_centers(im1, im2, pts):
    """Shift both images so the selected centers coincide."""
    p1, p2, p3, p4 = pts
    h1, w1, b1 = im1.shape
    h2, w2, b2 = im2.shape
    
    cx1, cy1 = find_centers(p1, p2)
    cx2, cy2 = find_centers(p3, p4)

    im1 = recenter(im1, cy1, cx1)
    im2 = recenter(im2, cy2, cx2)
    return im1, im2

def rescale_images(im1, im2, pts):
    """Scale images based on the length of the user-drawn segment."""
    p1, p2, p3, p4 = pts
    len1 = np.sqrt((p2[1] - p1[1])**2 + (p2[0] - p1[0])**2)
    len2 = np.sqrt((p4[1] - p3[1])**2 + (p4[0] - p3[0])**2)
    dscale = len2/len1
    if dscale < 1:
        im1 = _rescale(im1, dscale)
    else:
        im2 = _rescale(im2, 1.0 / dscale)
    return im1, im2

def rotate_im1(im1, im2, pts):
    """Rotate the first image so the reference segment lines up with the second."""
    p1, p2, p3, p4 = pts
    theta1 = math.atan2(-(p2[1] - p1[1]), (p2[0] - p1[0]))
    theta2 = math.atan2(-(p4[1] - p3[1]), (p4[0] - p3[0]))
    dtheta = theta2 - theta1
    im1 = _rotate(im1, dtheta * 180 / np.pi)
    return im1, dtheta

def match_img_size(im1, im2):
    """Trim or resize so both aligned images share dimensions."""
    h1, w1, c1 = im1.shape
    h2, w2, c2 = im2.shape
    if h1 < h2:
        im2 = im2[int(np.floor((h2-h1)/2.)) : -int(np.ceil((h2-h1)/2.)), :, :]
    elif h1 > h2:
        im1 = im1[int(np.floor((h1-h2)/2.)) : -int(np.ceil((h1-h2)/2.)), :, :]
    if w1 < w2:
        im2 = im2[:, int(np.floor((w2-w1)/2.)) : -int(np.ceil((w2-w1)/2.)), :]
    elif w1 > w2:
        im1 = im1[:, int(np.floor((w1-w2)/2.)) : -int(np.ceil((w1-w2)/2.)), :]
    if im1.shape != im2.shape:
        im2 = resize(
            im2,
            im1.shape,
            preserve_range=True,
            anti_aliasing=True,
        )
    return im1.astype(np.float32), im2.astype(np.float32)


def auto_center_align(im1, im2):
    """Fallback alignment that just center-crops both inputs."""
    h = min(im1.shape[0], im2.shape[0])
    w = min(im1.shape[1], im2.shape[1])

    def crop(img):
        top = int(np.floor((img.shape[0] - h) / 2.0))
        left = int(np.floor((img.shape[1] - w) / 2.0))
        return img[top: top + h, left: left + w]

    return match_img_size(crop(im1), crop(im2))

def align_images(im1, im2):
    try:
        pts = get_points(im1, im2)
    except Exception:
        print("Point selection interrupted; using automatic center alignment instead.")
        return auto_center_align(im1, im2)

    im1, im2 = align_image_centers(im1, im2, pts)
    im1, im2 = rescale_images(im1, im2, pts)
    im1, angle = rotate_im1(im1, im2, pts)
    im1, im2 = match_img_size(im1, im2)
    return im1.astype(np.float32), im2.astype(np.float32)


if __name__ == "__main__":
    # load the image
    # align the two images by calling align_images
    pass
