import cv2  # Computer Vision 2
import matplotlib.pyplot as plt

class ImagePaths:
    udenar = "./Data/udenar.jpg"
    pedri = "./Data/pedri.jpg"
    kurisu = './Data/kurisu.png'
    pastomap = './Data/pastomap.png'
    pastomap2 = './Data/pastomap2.png'
    
image_list = [
    {'name': "udenar", 'img': cv2.imread(ImagePaths.udenar, cv2.IMREAD_GRAYSCALE)},
    {'name': "pedri", 'img': cv2.imread(ImagePaths.pedri, cv2.IMREAD_GRAYSCALE)},
    {'name': "kurisu", 'img': cv2.imread(ImagePaths.kurisu, cv2.IMREAD_GRAYSCALE)},
    {'name': "pastomap", 'img': cv2.imread(ImagePaths.pastomap, cv2.IMREAD_GRAYSCALE)},
    {'name': "pastomap2", 'img': cv2.imread(ImagePaths.pastomap2, cv2.IMREAD_GRAYSCALE)},
]

def show_all_images():
    for image in image_list:
        print(f"Original Image Size: (height, width) {image['img'].shape}")
        plt.figure(figsize=(5, 5))
        plt.imshow(image['img'], cmap='gray')
        plt.title(f"Original Image: {image['name']}")
        plt.axis('off')
        plt.show()

######################################################################################    
# Interpolación con pastomap2.png
#####################################################################################

pastomap2 = {
    'original': image_list[-1]['img']
}

pastomap_width = pastomap2['original'].shape[1] * 3
pastomap_height = pastomap2['original'].shape[0] * 3

pastomap2.update({
    'nearest': cv2.resize(src=pastomap2['original'], dsize=(pastomap_height, pastomap_width), interpolation=cv2.INTER_NEAREST),
    'linear': cv2.resize(src=pastomap2['original'], dsize=(pastomap_height, pastomap_width), interpolation=cv2.INTER_LINEAR),
    'cubic': cv2.resize(src=pastomap2['original'], dsize=(pastomap_height, pastomap_width), interpolation=cv2.INTER_CUBIC),
    'nearest_exact': cv2.resize(src=pastomap2['original'], dsize=(pastomap_height, pastomap_width), interpolation=cv2.INTER_NEAREST_EXACT),
    'linear_exact': cv2.resize(src=pastomap2['original'], dsize=(pastomap_height, pastomap_width), interpolation=cv2.INTER_LINEAR_EXACT),
})

fig, axis = plt.subplots(2, 4, figsize=(18, 6))

p = 0
zoom = 500

offset_x, offset_y = (1500, 500)

for key, value in pastomap2.items():
    row = p // 4
    
    axis[row][p % (4-row)].imshow(value[
        int(offset_y * 100 / zoom) : int((offset_y + max(value.shape)) * 100 / zoom),
        int(offset_x * 100 / zoom) : int((offset_x + max(value.shape)) * 100 / zoom)
    ] if not key == 'original' else value, cmap='gray')
    axis[row][p % (4-row)].set_title(f"pastomap2 - {key.capitalize()} {'Image' if key == "original" else 'Interpolation'}")
    axis[row][p % (4-row)].axis('off')
    
    p += 1
    
    
plt.tight_layout
plt.show()
