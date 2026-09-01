import numpy as np
import numpy.typing as npt
import cv2
import matplotlib.pyplot as plt

from skimage import data

plt.rcParams['figure.figsize'] = (10, 5)

img1 = data.camera()
img2 = data.coins()

img2 = cv2.resize(img2, (img1.shape[1], img1.shape[0]))

overflow_add = img1 + img2
saturated_add = cv2.add(img1, img2)
normalized_add = cv2.addWeighted(src1=img1, alpha=0.5, src2=img2, beta=0.5, gamma=0)

overflow_diff = img1 - img2
saturated_diff = cv2.subtract(img1, img2)
absolute_diff = cv2.absdiff(img1, img2)

##########################################################################################################################################

h1, w1 = img1.shape

msk_circle = np.zeros((h1, w1), dtype=np.uint8)
cv2.circle(
    img=msk_circle,
    center=(w1 // 2, h1 // 2),
    radius=min(h1, w1) // 4,
    color=255,
    thickness=-1
)

msk_rect = np.zeros((h1, w1), dtype=np.uint8)
cv2.rectangle(
    img=msk_rect,
    pt1=(w1 // 3, h1 // 3),
    pt2=(2 * w1 // 3, 2 * h1 // 3),
    color=255,
    thickness=-1
)

# AND, OR, XOR, NOT: MISSING

##########################################################################################################################################

fig, axis = plt.subplots(3, 3)

i = 0

for img in (img1, img2, overflow_add, saturated_add, normalized_add, overflow_diff, saturated_diff, absolute_diff):
    current_row = (i+1) // 3
    current_col =  i % 2 if i < 2 else (i+1) % 3
    
    img_name = ""
    
    if i < 2:
        img_name = f"Image {i+1}" 
    
    elif i < 8: 
        img_name = f"{('Overflow', 'Saturated', 'Normalized')[current_col]}{('', ' Adition', ' Subtraction')[current_row]}"   
    
    axis[current_row][current_col].imshow(img, cmap='gray')
    axis[current_row][current_col].set_title(img_name)
    axis[current_row][current_col].axis('off')
    
    i += 1

plt.show()

fig2, axis2 = plt.subplots(2, 4)

j = 0

for img in (msk_circle, msk_rect, and_operator, or_operator, xor_operator, not_operator):
    current_row = (j+2) // 4
    current_col =  j % 2 if j < 2 else (j+2) % 4
    
    img_name = f"{('Circle', 'Rectangle')[current_col]} Mask"

    axis[current_row][current_col].imshow(img, cmap='gray')
    axis[current_row][current_col].set_title(img_name)
    axis[current_row][current_col].axis('off')
    
    j += 1

        