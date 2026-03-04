from PIL import Image
import numpy as np
import math

##############################################
# CONFIG
##############################################

UPSCALE_FACTOR = 2
EDGE_THRESHOLD = 25
SHARPEN_STRENGTH = 1.2

##############################################
# IMAGE LOAD
##############################################

def load_image(path):
    img = Image.open(path).convert("RGB")
    return np.array(img)

def save_image(arr, path):
    Image.fromarray(arr.astype(np.uint8)).save(path)

##############################################
# BASIC UTILITIES
##############################################

def clamp(v):
    return max(0, min(255, int(v)))

def color_diff(a, b):
    return np.sqrt(
        (int(a[0])-int(b[0]))**2 +
        (int(a[1])-int(b[1]))**2 +
        (int(a[2])-int(b[2]))**2
    )

def avg2(a,b):
    return (a.astype(int)+b.astype(int))//2

def avg4(a,b,c,d):
    return (a.astype(int)+b.astype(int)+c.astype(int)+d.astype(int))//4

##############################################
# EDGE DETECTION
##############################################

def edge_strength(A,B,C,D):
    return (
        color_diff(A,B)+
        color_diff(A,C)+
        color_diff(B,D)+
        color_diff(C,D)
    )/4

##############################################
# GRADIENT DIRECTION
##############################################

def gradient_pixel(A,B,C,D):

    horiz = color_diff(A,B)+color_diff(C,D)
    vert  = color_diff(A,C)+color_diff(B,D)

    if horiz > vert:
        return avg2(A,C)
    elif vert > horiz:
        return avg2(A,B)
    else:
        return avg4(A,B,C,D)

##############################################
# SMART INTERPOLATION
##############################################

def smart_interpolate(A,B,C,D):

    edge = edge_strength(A,B,C,D)

    if edge > EDGE_THRESHOLD:
        return gradient_pixel(A,B,C,D)

    return avg4(A,B,C,D)

##############################################
# UPSCALE ENGINE
##############################################

def upscale(img):

    h,w,c = img.shape
    new = np.zeros((h*2,w*2,3),dtype=np.uint8)

    for i in range(h-1):
        for j in range(w-1):

            A = img[i,j]
            B = img[i,j+1]
            C = img[i+1,j]
            D = img[i+1,j+1]

            new[2*i,2*j] = A
            new[2*i,2*j+1] = avg2(A,B)
            new[2*i+1,2*j] = avg2(A,C)

            center = smart_interpolate(A,B,C,D)
            new[2*i+1,2*j+1] = center

    return new

##############################################
# SHARPEN FILTER
##############################################

def sharpen(img):

    kernel = np.array([
        [0,-1,0],
        [-1,5,-1],
        [0,-1,0]
    ])

    h,w,_ = img.shape
    out = img.copy()

    for y in range(1,h-1):
        for x in range(1,w-1):

            region = img[y-1:y+2,x-1:x+2]

            for c in range(3):
                val = np.sum(region[:,:,c]*kernel)
                out[y,x,c]=clamp(val*SHARPEN_STRENGTH)

    return out

##############################################
# EDGE ENHANCEMENT
##############################################

def enhance_edges(img):

    h,w,_=img.shape
    out=img.copy()

    for y in range(1,h-1):
        for x in range(1,w-1):

            gx = color_diff(img[y,x-1],img[y,x+1])
            gy = color_diff(img[y-1,x],img[y+1,x])

            strength=(gx+gy)/2

            if strength>30:
                out[y,x]=clamp_pixel(img[y,x]*1.1)

    return out

def clamp_pixel(p):
    return np.array([clamp(v) for v in p])

##############################################
# MULTI PASS UPSCALE
##############################################

def multi_upscale(img,passes=2):

    out=img

    for i in range(passes):
        print("Upscale pass",i+1)
        out=upscale(out)
        out=sharpen(out)

    return out

##############################################
# DETAIL BOOST
##############################################

def detail_boost(img):

    blur = img.copy()

    h,w,_=img.shape

    for y in range(1,h-1):
        for x in range(1,w-1):

            blur[y,x]=avg4(
                img[y,x],
                img[y-1,x],
                img[y+1,x],
                img[y,x-1]
            )

    mask = img-blur
    result = img + mask*0.7

    return np.clip(result,0,255)

##############################################
# MAIN PIPELINE
##############################################

def process(input_path,output_path):

    img=load_image(input_path)

    print("Initial:",img.shape)

    img=multi_upscale(img,2)
    img=detail_boost(img)
    img=sharpen(img)

    print("Final:",img.shape)

    save_image(img,output_path)

##############################################
# RUN
##############################################

if __name__=="__main__":
    process("low.jpg","high.png")
