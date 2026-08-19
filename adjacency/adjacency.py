#######################################

import numpy as np
import numpy.typing as npt
import matplotlib.pyplot as plt

#######################################

def calculate_neighbour(candidate_coords: list[tuple[int]], matrix_size: tuple[int]):
    return [coord for coord in candidate_coords if 0 <= coord[0] < matrix_size[0] and 0 <= coord[1] < matrix_size[1]] 


def neighbour_0(pixel_coords: tuple[int], matrix_size: tuple[int]) -> list[float]:
    row, col = pixel_coords
    candidate_coords = [(row - 1, col - 1), (row + 1, col + 1), (row + 1, col - 1), (row - 1, col + 1)]
    return calculate_neighbour(candidate_coords, matrix_size)
    
def neighbour_4(pixel_coords: tuple[int], matrix_size: tuple[int]) -> list[float]:
    row, col = pixel_coords
    candidate_coords = [(row - 1, col), (row + 1, col), (row, col - 1), (row, col + 1)]
    return calculate_neighbour(candidate_coords, matrix_size)

def neighbour_8(pixel_coords: tuple[int], matrix_size: tuple[int]) -> list[float]:
    return neighbour_4(pixel_coords, matrix_size) + neighbour_0(pixel_coords, matrix_size)    


matrix = np.array([
    [0, 1, 1, 0, 0],
    [0, 0, 1, 0, 0],
    [0, 1, 0, 0, 1],
    [0, 1, 1, 0, 1],
    [0, 0, 0, 0, 0],
])

#################################################

p_example = (2, 0)

print(f"Neighbours for p = {p_example}")
print(f"------------------------------\n")
print(f"N0: {neighbour_0(p_example, matrix.shape)}")
print(f"N4: {neighbour_4(p_example, matrix.shape)}")
print(f"N8: {neighbour_8(p_example, matrix.shape)}")

#################################################

fig, axis = plt.subplots(figsize=(5, 5))
axis.imshow(matrix, cmap='gray_r')

for r in range(matrix.shape[0]):
    for c in range(matrix.shape[1]):
        axis.text(c, r, f'({r}, {c})', ha='center', va='center', color='red' if matrix[r][c] == 0 else 'yellow', fontsize=8)
        
axis.set_title('Example matrix (5 x 5)')
plt.show()
