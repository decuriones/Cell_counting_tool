import numpy as np
import matplotlib.pyplot as plt
from scipy import ndimage

''' Source of information for the algorithm : https://www.sfu.ca/~jtmulhol/py4math/linalg/ap-image-edge/'''

# Importing the image
def count_cells(image_path):
    img = plt.imread(image_path)
    return img

# Converting the image to grayscale
def rgb2gray(rgb):
    return np.dot(rgb[...,:3], [0.2989, 0.5870, 0.1140])

# Noise reduction using Gaussian filter
''' Edge detection is affected by noise, so first we smooth out the image. The selection of the size of the Gaussian kernel with affect the performance of the edge detector. The larger the size, the lower the sensitivity to noise. A 
 5x5 kernel is an acceptable size for most cases. '''

def gaussian_filter(image, kernel_size=5, sigma=1):
    size = int(kernel_size) // 2 # The size of the kernel is determined to center the matrix around the pixel being processed. For a 5x5 kernel, the size is 2, which means the kernel will extend 2 pixels in each direction from the center pixel.
    x, y = np.mgrid[-size:size+1, -size:size+1] # The x and y arrays are created using np.mgrid, which generates a mesh grid of coordinates. The range is from -size to size+1, creating a grid that covers the area of the kernel.
    normal = 1 / (2.0 * np.pi * sigma**2) # The normal coefficient is the a in the formula f(x) = a * exp(-((x - b)**2 / (2*c**2))), where a is the height of the curve's peak, b is the position of the center of the peak, and c controls the width of the bell curve. In this case, a is calculated as 1 divided by (2 times pi times sigma squared), which normalizes the Gaussian function.
    g =  np.exp(-((x**2 + y**2) / (2.0*sigma**2))) * normal # gaussian fct
    return ndimage.convolve(image,g)

# Edge detection using Sobel filters
def sobel_filters(img):
    ''' input: a gray scale image
       output: the gray scale edge detection image, and direction matrix theta'''
    Kx = np.array([[1, 2, 1], [0, 0, 0], [-1, -2, -1]], np.float32) # sobel filter for x direction, which detects vertical edges. The positive values on the left side of the kernel will enhance the intensity of pixels in that direction, while the negative values on the right side will suppress the intensity of pixels in that direction. The center row with zeros will not contribute to the edge detection, as it does not affect the intensity of pixels in either direction.
    Ky = np.array([[1, 0, -1], [2, 0, -2], [1, 0, -1]], np.float32) # sobel filter for y direction, which detects horizontal edges. The positive values on the top of the kernel will enhance the intensity of pixels in that direction, while the negative values on the bottom will suppress the intensity of pixels in that direction. The center column with zeros will not contribute to the edge detection, as it does not affect the intensity of pixels in either direction.

    Ix = ndimage.convolve(img, Kx)
    Iy = ndimage.convolve(img, Ky)

    G = np.hypot(Ix, Iy) # The np.hypot function computes the square root of the sum of squares of its arguments, which is used to calculate the magnitude of the gradient at each pixel. The gradient magnitude represents the strength of the edges in the image, with higher values indicating stronger edges. By combining the horizontal and vertical gradients (Ix and Iy), we can obtain a more accurate representation of the edges in the image.
    G = G / G.max() * 255 # This line take the square root of sum of squares for both x and y and evaluate it compared to the maximum value reached
    theta = np.arctan2(Iy, Ix)  # x is vertical, y is horizontal - angle measured off x axis.

    return (G, theta)


# '''!!!!! Further the understanding later !!!!! => ne semble pas nécessaire '''
def edge_thinning(img, D):
    '''input: Intensity Matrix img, and direction matrix D'''
    M, N = img.shape
    Z = np.zeros((M,N), dtype=np.int32)
    angle = D * 180. / np.pi   # convert direction matrix from radians to degrees
    angle[angle < 0] += 180 # map all angles from 0 to 180

    for i in range(1,M-1):
        for j in range(1,N-1):
            try:
                q = 255
                r = 255

               #angle 0
                if (0 <= angle[i,j] < 22.5) or (157.5 <= angle[i,j] <= 180):
                    q = img[i+1, j]
                    r = img[i-1, j]
                #angle 45
                elif (22.5 <= angle[i,j] < 67.5):
                    q = img[i-1, j-1]
                    r = img[i+1, j+1]
                #angle 90
                elif (67.5 <= angle[i,j] < 112.5):
                    q = img[i, j+1]
                    r = img[i, j-1]
                #angle 135
                elif (112.5 <= angle[i,j] < 157.5):
                    q = img[i+1, j-1]
                    r = img[i-1, j+1]

                if (img[i,j] >= q) and (img[i,j] >= r):
                    Z[i,j] = img[i,j]
                else:
                    Z[i,j] = 0

            except IndexError as e:
                pass

    return Z

def dbl_threshold(img, lowThresholdRatio=0.05, highThresholdRatio=0.09):

    highThreshold = img.max() * highThresholdRatio;
    lowThreshold = highThreshold * lowThresholdRatio;

    M, N = img.shape
    res = np.zeros((M,N), dtype=np.int32)

    weak = np.int32(25)
    strong = np.int32(255)

    strong_i, strong_j = np.where(img >= highThreshold)
    zeros_i, zeros_j = np.where(img < lowThreshold)

    weak_i, weak_j = np.where((img <= highThreshold) & (img >= lowThreshold))

    res[strong_i, strong_j] = strong
    res[weak_i, weak_j] = weak

    return (res, weak, strong)

def hysteresis(img, weak, strong=255):
    M, N = img.shape  
    for i in range(1, M-1):
        for j in range(1, N-1):
            if (img[i,j] == weak):
                try:
                    if ((img[i+1, j-1] == strong) or (img[i+1, j] == strong) or (img[i+1, j+1] == strong)
                        or (img[i, j-1] == strong) or (img[i, j+1] == strong)
                        or (img[i-1, j-1] == strong) or (img[i-1, j] == strong) or (img[i-1, j+1] == strong)):
                        img[i, j] = strong
                    else:
                        img[i, j] = 0
                except IndexError as e:
                    pass
    return img

# Importing and modifying the image
img = count_cells(r"C:\Users\ELOUAN\Desktop\INRS\Tools\Cell_counting\Pic\instance_image_countingslide.jpg")
img_gb = rgb2gray(img)
img_filtered = gaussian_filter(img_gb)

# apply Sobel Filters
img_sobel, theta = sobel_filters(img_filtered)

# apply edge thinning
img_thinned = edge_thinning(img_sobel, theta)

# apply double thresholding
#img_thresholded, weak, strong = dbl_threshold(img_thinned)

# apply hysteresis
#img_hysteresis = hysteresis(img_thresholded, weak, strong)

# display image
plt.imshow(img_sobel, cmap="gray")
plt.show()