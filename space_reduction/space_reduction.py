import numpy as np
import numpy.typing as npt
import matplotlib.pyplot as plt
from PIL import Image

import math

class ImagePaths:
    udenar = "./Data/udenar.jpg"
    pedri = "./Data/pedri.jpg"

class ImageColorTypes:
    grayscale = "L"


#   La cantidad de píxeles de cada imagen se relaciona con el muestreo
#   La cantidad de niveles del color se relaciona con la cuantización


def homogenize_image(img_array: npt.NDArray, level: int, original_ppl: int) -> npt.NDArray:
    ppl: int = math.ceil(original_ppl / level)
    return np.floor(img_array / ppl) * ppl

def create_exercise(level: int, original_ppl: int) -> dict:
    exercise_dict = {'level': level}
    exercise_dict.update({'img': homogenize_image(img_array=img_array, level=exercise_dict['level'], original_ppl=original_ppl)})
    return exercise_dict


image_exercises = []

img_udenar = Image.open(ImagePaths.udenar)
img_pedri = Image.open(ImagePaths.pedri)

for img, name in ((img_udenar, "udenar"), (img_pedri, "pedri")):
    img_dict = {
        'name': name,
        'exercises': []
    }
    
    print(f"PROCESSING IMAGE: {name}")

    img_g = img.convert(ImageColorTypes.grayscale)
    img_array = np.array(img_g).astype(float)
    
    img_dict['exercises'].append({'level': 256, 'img': img_array})

    print(f"Image Size: {img_array.shape}")
    print(f"Min intensity value: {img_array.min()}")
    print(f"Max intensity value: {img_array.max()}")


    #   Reducción de niveles de gris a 8
    #
    #	L * P = Lo
    #
    #	Lo: Nivel original de la imagen
    #	L: Niveles de agrupación (directamente proporcional a la resolución)
    #	P: Píxeles aproximados por grupo (inversamente proporcional a la resolución) = ppl

    #   Como nosotros necesitamos saber en qué nivel se encuentra
    #   cada píxel, nos conviene que esté de la forma L = Lo / P

    #   En este caso, como son 8 niveles los que vamos a usar, determinamos
    #   que 8 * P = 256, es decir P = 256 / 8 = 32

    #   Sabiendo esto, calculamos en qué nivel está cada píxel de la forma
    #   Li = Lio / 32

    #   Al final, volvemos a multiplicar el 32 para dejarle la intensidad original al píxel
    
    img_dict['exercises'].append(create_exercise(level=8, original_ppl=256))
    img_dict['exercises'].append(create_exercise(level=2, original_ppl=256))
    img_dict['exercises'].append(create_exercise(level=20, original_ppl=256))
    img_dict['exercises'].append(create_exercise(level=64, original_ppl=256))
        
    fig, axis = plt.subplots(1, len(img_dict['exercises']), figsize=(15, 5))
    
    fig.suptitle(img_dict['name'].capitalize())
    imgs = 0
    
    for exercise in img_dict['exercises']:        
        axis[imgs].imshow(exercise['img'], cmap='gray', vmin=0, vmax=255)
        axis[imgs].set_title(f"{imgs+1}° Image - {exercise['level']} levels : {int(math.log(exercise['level'], 2))}b")
        axis[imgs].axis('off')
        
        imgs += 1
            
            
    plt.tight_layout()
    plt.show()
       
    image_exercises.append(img_dict)
    