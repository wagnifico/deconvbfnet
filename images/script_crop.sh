#!/bin/bash
# Script to crop the images

# separating the colorbars
for f in 01000 04000 16000
do
    convert \
	"maps_predefined_N007_002_f${f}Hz_CBF_withSources.png" \
        -crop 200x815+720+112 \
        "colorbar_f${f}Hz.png"
done

# cropping the images
for filename in maps_*.png
do
    convert \
        ${filename} \
	-crop 695x815+32+112 \
	"cropped_${filename}"
done
