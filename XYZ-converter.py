import math 
from . import listed 
measurement_data = listed

#2 GPS X,Y coordinates
x1=''
y1=''
x2=''
y2=''

semt1=''
semt2=''

# Z values (exp. 116.254) 
h1=''
h2=''

#totalstation height
A1=''
A2=''



def gon_to_rad(gon):
    return gon * (math.pi / 200.0)


results = {}

for pt_id, data in measurement_data.items():
    # The first 39 points were measured from position 1.
    if pt_id < 39:
        x_base, y_base = x1, y1
        s_base = semt1
        h_base = h1
        a_base = A1
    else:
        # others position 2.
        x_base, y_base = x2, y2
        s_base = semt2
        h_base = h2
        a_base = A2

    ya = data["YA"]
    da = data["DA"]
    ym = data["YM"]
    em = data["EM"]

    total_semt_gon = ya + s_base
    total_semt_rad = gon_to_rad(total_semt_gon)
    da_rad = gon_to_rad(da)

    y = y_base + math.sin(total_semt_rad) * ym
    x = x_base + math.cos(total_semt_rad) * ym
    z = a_base + h_base + em * math.cos(da_rad)

    print(pt_id, round(x, 4), round(z, 3), round(y, 4), "\n")
