import os
import sys

# 把 data_generation 文件夹（tests/ 的父目录）加入 sys.path，
# 使 `import power_profile / utils / main / heat_equation` 可用。
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
