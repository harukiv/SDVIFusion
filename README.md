# Missing No More: Dictionary-Guided Cross-Modal Image Fusion under Missing Infrared
 This paper has been accpeted by AAAI 2027

##  Environment
- Python >= 3.8
- PyTorch == 1.8.1 is recommended
- opencv-python == 4.13.0.92
- tqdm
- mmcv-full == 1.2.7
- fvcore == 0.1.5

## Train
The model is trained in three stages: JSRL, VGII and AFRI. 

First, the shared dictionary and the weights of the coefficient encoding and decoding network used in the subsequent stage are obtained through the JSRL training. Among them, the weight of the dictionary is saved as **dictionary.pth**. Subsequently, we continued to train the VGII module, obtaining the corresponding weights for the pseudo-infrared inference network. Finally, the AFRI module is re-trained to obtain the fusion result.

##  Test
The model was trained on different datasets, and the fusion weights were different on each dataset: MSRS, FLIR, and KAIST.

All the model weights will be uploaded successively to [Google Drive Link](https://drive.google.com/drive/folders/154jeD1NgNDXg8rEMSzNg4He5Vd9-Uc5q?usp=sharing)
