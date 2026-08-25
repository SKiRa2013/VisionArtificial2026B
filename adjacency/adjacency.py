###################################################################################################################################################

import numpy as np
import numpy.typing as npt
import matplotlib.pyplot as plt

###################################################################################################################################################

def calculate_neighbour(candidate_coords: list[tuple[int]], matrix_size: tuple[int]) -> list[float]:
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

###################################################################################################################################################

def adjacency_4(p_coords: tuple[int], q_coords: tuple[int], matrix: npt.NDArray, validation_set: set[int]) -> bool:
    value_p = matrix[p_coords]
    value_q = matrix[q_coords]
    neighbours4_coords = neighbour_4(p_coords, matrix.shape)
    
    return (value_p in validation_set) and (value_q in validation_set) and (q_coords in neighbours4_coords)

def adjacency_8(p_coords: tuple[int], q_coords: tuple[int], matrix: npt.NDArray, validation_set: set[int]) -> bool:
    value_p = matrix[p_coords]
    value_q = matrix[q_coords]
    neighbours8_coords = neighbour_8(p_coords, matrix.shape)
    
    return (value_p in validation_set) and (value_q in validation_set) and (q_coords in neighbours8_coords)

def adjacency_m(p_coords: tuple[int], q_coords: tuple[int], matrix: npt.NDArray, validation_set: set[int]) -> bool:
    if not (matrix[p_coords] in validation_set and matrix[q_coords] in validation_set):
        return False
    
    n4_p = neighbour_4(p_coords, matrix.shape)
    
    if q_coords in n4_p:
        return True

    if q_coords in neighbour_0(p_coords, matrix.shape):
        value_intersection = set(n4_p) & set(neighbour_4(q_coords, matrix.shape))
        return len([intersect_pos for intersect_pos in value_intersection if matrix[intersect_pos] in validation_set]) == 0
    
    return False

###################################################################################################################################################

def euclidean_distance(p_coords: tuple[int], q_coords: tuple[int]) -> float:    # De distance
    return np.linalg.norm(np.array(p_coords) - np.array(q_coords))

def cityblock_distance(p_coords: tuple[int], q_coords: tuple[int]) -> float:    # D4 distance
    subtraction = (np.array(p_coords) - np.array(q_coords))
    return abs(subtraction[0]) + abs(subtraction[1])

def chessboard_distance(p_coords: tuple[int], q_coords: tuple[int]) -> float:   # D8 distance
    subtraction = (np.array(p_coords) - np.array(q_coords))
    return max(abs(subtraction[0]), abs(subtraction[1]))

###################################################################################################################################################

matrix = np.array([
    [0, 1, 1, 0, 0],
    [0, 0, 1, 0, 0],
    [0, 1, 0, 0, 1],
    [0, 1, 1, 0, 1],
    [0, 0, 0, 0, 0],
])

###################################################################################################################################################

p0_example = (2, 0)

print(f"Neighbours for p0 = {p0_example}")
print(f"------------------------------\n")
print(f"N0: {neighbour_0(p0_example, matrix.shape)}")
print(f"N4: {neighbour_4(p0_example, matrix.shape)}")
print(f"N8: {neighbour_8(p0_example, matrix.shape)}")

p_example = (2, 1)
q_example = (1, 2)
v_example = {1}

print(f"Adjacency between {p_example = } and {q_example = }")
print(f"4-adjacency: {adjacency_4(p_example, q_example, matrix, v_example)}")
print(f"8-adjacency: {adjacency_8(p_example, q_example, matrix, v_example)}")
print(f"m-adjacency: {adjacency_m(p_example, q_example, matrix, v_example)}")

print(f"Distances between {p_example = } and {q_example = }")
print(f"Euclidean (De): {euclidean_distance(p_example, q_example):0.6f}")
print(f"City-Block (D4): {cityblock_distance(p_example, q_example):0.6f}")
print(f"Chessboard (D8): {chessboard_distance(p_example, q_example):0.6f}")


###################################################################################################################################################

fig, axis = plt.subplots(figsize=(5, 5))
axis.imshow(matrix, cmap='gray_r')

for r in range(matrix.shape[0]):
    for c in range(matrix.shape[1]):
        axis.text(c, r, f'{"P\n" if c == p_example[0] and r == p_example[1] else ""}{"Q\n" if c == q_example[0] and r == q_example[1] else ""}({r}, {c})', ha='center', va='center', color='red' if matrix[r][c] == 0 else 'yellow', fontsize=8)
        
axis.scatter([p_example[1]], [p_example[0]], s=1000, facecolors='none', edgecolors='lime', linewidths=2, label='p')
axis.scatter([q_example[1]], [q_example[0]], s=1000, facecolors='none', edgecolors='red', linewidths=2, label='q')        
# axis.legend(loc='upper right')

axis.set_title('Example matrix (5 x 5)')
plt.show()

###################################################################################################################################################
