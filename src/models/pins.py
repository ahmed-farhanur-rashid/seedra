"""Pretrained artifact identities keyed by the frozen encoder registry plus verified extensions."""

from typing import NamedTuple

from .registry import ENCODERS, Encoder


class Pin(NamedTuple):
    revision: str
    sha256: str


# Verified encoder extensions added without modifying SHA-256-locked src/models/registry.py.
EXTRA_ENCODERS: dict[str, Encoder] = {
    "densenet201": Encoder("densenet201.tv_in1k", 1920, cam="features"),
    "convnext_tiny_dinov3": Encoder("convnext_tiny.dinov3_lvd1689m", 768, cam="stages.3"),
}
ALL_ENCODERS: dict[str, Encoder] = {**ENCODERS, **EXTRA_ENCODERS}


PINS = {
    "resnet50": Pin(
        "767268603ca0cb0bfe326fa87277f19c419566ef",
        "773525d5821de224f8f30c33377b7a795d7863e08522698200d3217d3f2a41bb",
    ),
    "dinov3_vit_base": Pin(
        "c6a5fb7d12bbd3cf3b0079253141c3332aaed7da",
        "1f9ed8a2378d65e24bb710ba522ac9fa7be4e036d7aefb4384ce022833926332",
    ),
    "swinv2_tiny": Pin(
        "9fc48f948b7a735e67e0a06a9fd5a57d9f5b26e2",
        "c47f52b4556ff4436aa9502f5efbc93aac77fdab42d9d70dd845931757ff5d65",
    ),
    "convnext_dino": Pin(
        "8e953102486d832f58e073cb4080f04001bb71ca",
        "afa69ae6094b5b04a48810de78c52c92d4cbb6d9436462f07bf36defb09e26c1",
    ),
    "convnext_v2": Pin(
        "bea9dc139d5981aff6ce4d6d9690086e45ad8b56",
        "972bcbb8d9965eca7a2f72d9592f54dfc890f9e6aef920cea4269963f46f2f42",
    ),
    "swinv2_base": Pin(
        "d03ed83269d552cabb3205adcfb1234907c77fa9",
        "5f07af23e9511bf6fde3f09a29b5ad637196f3a3754a38323d745a77a63a1161",
    ),
    "maxvit_base": Pin(
        "bcf319b3225471c388bc680440f9fd45db74586d",
        "81cdb9d0c4697a0cee85e768bc45338ff0bdfd4c5e35058fb5d4cca75f58e100",
    ),
    "resnet18": Pin(
        "491b427b45c94c7fb0e78b5474cc919aff584bbf",
        "80c49dee3da4822c009c5a7fe591e9223c5a2cfcf95a4067ca4dfb5a7b89c612",
    ),
    "mobilenetv2_100": Pin(
        "5afa12513b048c79b9147a5d210e9bdc50035481",
        "55ea4fb3a96010b933710ebf44fc965b070d5cd054d3f35e44f2d1320b4a714e",
    ),
    "mobilenetv3_large_100": Pin(
        "96f46a1c52932f27492dff66c72378eb99b443a7",
        "f425af34cc1cead2b5d6211f789a1f30b94835dc32f9c0fcc5a916e4fd2dde85",
    ),
    "tf_efficientnetv2_s": Pin(
        "ea9abc143ea2b9d8e1ec1de277bce02149b9cf0e",
        "6f1933fb6c0d760eae03863ad0110570393e16c0610f8fe94dc9f978e52ec59c",
    ),
    "convnext_tiny": Pin(
        "aa096f03029c7f0ec052013f64c819b34f8ad790",
        "a1aefa409b513cf209b085424eb3efffe4e4a9f511491bc2c12ea35209e6bb95",
    ),
    "deit_small_patch16_224": Pin(
        "91327a9c99f98fe6b524cd4d397b7226b80e1365",
        "1e747b4a8d0df2cfbd3c450e8c97685d867448ab0c2ddbfb34b6885f5cb23e5b",
    ),
    "swin_tiny_patch4_window7_224": Pin(
        "4cc3a7275b50b53a7bec45f32c236ebe64227cff",
        "fb01861f793143135fa0d6cd97b1631e4b33eaa3ee162bbea9e62de1c76ebac1",
    ),
    "mobilevit_s": Pin(
        "b531fe564ef88515b1aa1743ad4c40452b9f80ee",
        "87f5585cb61814a5e18920d556772ed9c3af6c9ad72b6cf798c654021c306f81",
    ),
    "maxvit_tiny_tf_224": Pin(
        "041f2cce4d74c7539d63aa9fb85786e78072d487",
        "e3998ec8e5f70ad5fa7682a1fa211b76d4adcb775f809b976b1a60506be113e6",
    ),
    "densenet201": Pin(
        "8d2e0f14ef7363343a1a15d6535db01e161ab3a9",
        "0f5db56213cd09ba5b4c53ddcdab0ae1c9a11bbd8fc07f0da71b0c099b2fd971",
    ),
    "convnext_tiny_dinov3": Pin(
        "39c7bb32f83c11bbb13cb23058f8852a4dac88ed",
        "a7637753a2e85d709d1a5474e13382d39e7bc581a35868b477585c970f36847f",
    ),
}
