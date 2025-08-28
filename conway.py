# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "numpy==2.2.3",
#   "numba==0.61.2",
#   "pygame==2.6.1",
# ]
# ///

import numpy as np
#from numba import njit
import pygame
import itertools as it
from time import monotonic

# turns out numba takes longer to compile than the average game lasts :)
#@njit
def step(g: np.ndarray, r: int, c: int) -> np.ndarray:
  g[ :, 0] = g[ :,-2]
  g[ :,-1] = g[ :, 1]
  g[ 0, :] = g[-2, :]
  g[-1, :] = g[ 1, :]
  g[ 0, 0] = g[-2,-2]
  g[ 0,-1] = g[-2, 1]
  g[-1, 0] = g[ 1,-2]
  g[-1,-1] = g[ 1, 1]
  n = (
    g[:-2, :-2] + g[1:-1, :-2] + g[2:, :-2] +
    g[:-2,1:-1] +                g[2:,1:-1] +
    g[:-2,2:  ] + g[1:-1,2:  ] + g[2:,2:  ]
  )
  ng = np.zeros(shape=(r+2, c+2), dtype=np.int8)
  ng[1:-1,1:-1] = (n == 3) | ((n == 2) & g[1:-1,1:-1])
  return ng

rows = 48
cols = 48
# print("jit compiling...")
lg = step(np.zeros((rows+2,cols+2), dtype=np.int8), rows, cols)
# print("done")
g = np.random.randint(0, 2, size=(rows+2, cols+2), dtype=np.int8)
white = (255,255,255)
pygame.init()
screen = pygame.display.set_mode((20*(rows+1), 20*(cols+1)))
f = pygame.Surface((20,20))
f.fill(white)
uf = pygame.Surface((20,20))
pygame.draw.rect(uf, white, (0.5,0.5,20,20), 1)
for (r, c), v in zip(it.product(range(rows), range(cols)), np.nditer(g[1:-1,1:-1])):
  screen.blit(f if v == 1 else uf, (20*c, 20*r))
pygame.display.flip()

start = monotonic()
for i in range(10000):
  ng = step(g, rows, cols)
  if not np.any(ng):
    print(f"grid has completely died out at iter {i}")
    break
  elif np.array_equal(ng[1:-1,1:-1], g[1:-1,1:-1]):
    print(f"grid stabilized at iter {i}")
    break
  elif np.array_equal(ng[1:-1,1:-1], lg[1:-1,1:-1]):
    print(f"grid metastabilized at iter {i}")
    break
  else:
    g, lg = ng, g
  for (r, c), v in zip(it.product(range(rows), range(cols)), np.nditer(g[1:-1,1:-1])):
    if v ^ lg[r+1,c+1]:
      screen.blit(f if v == 1 else uf, (20*c,20*r))
  pygame.display.flip()
stop = monotonic()
if i == 9999:
  print("grid survived > 10000 iterations")
print(f"average fps: {i/(stop-start):.3f}")
pygame.quit()