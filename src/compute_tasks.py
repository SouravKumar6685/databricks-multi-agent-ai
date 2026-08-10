def compute_square(x):
    return x * x

def faulty_compute_cube(x):
    # Intentional bug: missing return statement
    cube = x * x * x

# This will raise a TypeError when an agent tries to utilize the output
# cube_value = faulty_compute_cube(3)
# print(f"Cube: {cube_value:.2f}")