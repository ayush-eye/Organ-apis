"""Organ registry (fields used by the API). preprocess "auto" is resolved by convert.py."""


def organ(display_name, modality, checkpoint, preprocess, classes):
    return {"display_name": display_name, "modality": modality, "checkpoint": checkpoint,
            "preprocess": preprocess, "classes": classes}


ORGAN_REGISTRY = {
    "brain": organ("Brain Tumor", "MRI", "hq2cl_brain_tumor_final.keras", "brain",
                   ["No Tumor", "Tumor"]),
    "lung": organ("Lung Cancer", "Histopathology", "best_classical_cnn_lung.keras", "none",
                  ["Adenocarcinoma", "Benign", "Large Cell Carcinoma", "Normal",
                   "Small Cell Carcinoma", "Squamous Cell Carcinoma"]),
    "breast": organ("Breast Tumor", "Ultrasound", "BUSI_MobileNetV2_Model.keras", "none",
                    ["Benign", "Malignant", "Normal"]),
    "liver": organ("Liver Tumor", "CT", "mobilenetv2_liver_final.keras", "auto",
                   ["Angiosarcoma", "Cholangiocarcinoma", "Healthy", "Hemangioma",
                    "Hepatocellular_Carcinoma"]),
    "skin": organ("Skin Lesion", "Dermoscopy", "skin_disease_ResNet18_11_classes.keras", "auto",
                  ["Eczema", "Melanoma", "Atopic Dermatitis", "Basal Cell Carcinoma",
                   "Melanocytic Nevi", "Benign Keratosis-like Lesions",
                   "Psoriasis/Lichen Planus", "Seborrheic Keratoses",
                   "Tinea/Ringworm/Candidiasis", "Warts/Molluscum/Viral Infections"]),
}
