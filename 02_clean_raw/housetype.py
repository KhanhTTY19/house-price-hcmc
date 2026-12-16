"""Common house type of the two sites: street-front house, alley house, villa / terraced house."""
FRONT, ALLEY_H, VILLA = "Nhà mặt tiền", "Nhà hẻm", "Biệt thự/Nhà liền kề"
BOX = {"Nhà mặt phố, mặt tiền": FRONT, "Nhà mặt tiền": FRONT, "Nhà ngõ, hẻm": ALLEY_H, "Nhà trong hẻm": ALLEY_H,
       "Nhà phố liền kề": VILLA, "Nhà biệt thự": VILLA, "Biệt thự, nhà liền kề": VILLA, "Biệt thự/Nhà liền kề": VILLA}
