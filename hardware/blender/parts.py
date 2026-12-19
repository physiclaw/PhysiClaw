"""Bind each animation channel to a CAD component or a procedural detail.

The timeline uses stable indices. A CAD part is identified by its procedure,
label and occurrence within that procedure. Repeated hardware shares a label.
"""

from collections import Counter

# The cable is a separate curve from the webcam and its strain relief.
CAMERA_LEAD = 376

# The exposed foot screw returns to its full length as it clears the corner bolt.
FOOT_EXTENSION_MM = 4.0

# Each row gives the first channel index, the procedure and its component order.
_LAYOUT: dict[str, tuple[str, ...]] = {
    # 000
    "frame_10_extrusion_tnut": (
        "Extrusion2040_345mm_cb",
        "TNut_standard_M5",
        "TNut_standard_M5",
    )
    * 2
    + ("Extrusion2040_190mm",)
    + ("TNut_standard_M5",) * 4
    + ("Extrusion2040_190mm",),
    # 012
    "frame_20_SHCS": ("Screw_SHCS_M6x20",) * 8,
    # 020
    "frame_30_bracket_tnut": (
        "FlatBracket",
        "TNut_hammer_M5",
        "TNut_hammer_M5",
        "Screw_BHCS_M5x10",
        "Screw_BHCS_M5x10",
    )
    * 4,
    # 040
    "frame_40_bumper_tnut": ("Bumper", "TNut_hammer_M5", "Screw_BHCS_M5x16") * 4,
    # 052
    "phone_10_extrusion": (
        "Extrusion1020_230mm",
        "Screw_BHCS_M5x16",
        "Screw_BHCS_M5x16",
        "TNut_hammer_M5",
        "TNut_hammer_M5",
    )
    * 2,
    # 062
    "phone_20_bed_tnut": ("PhoneBed",)
    + ("Screw_FHCS_M3x8",) * 4
    + ("TNut_hammer_M3",) * 4,
    # 071
    "linear_10_y": (
        "Linear rail",
        "Carriage",
        "Screw_BHCS_M3x8",
        "TNut_hammer_M3",
        "Screw_BHCS_M3x8",
        "TNut_hammer_M3",
        "Screw_BHCS_M3x8",
        "TNut_hammer_M3",
        "Screw_BHCS_M3x8",
        "TNut_hammer_M3",
        "Screw_BHCS_M3x8",
        "TNut_hammer_M3",
        "Screw_BHCS_M3x8",
        "TNut_hammer_M3",
        "Screw_BHCS_M3x8",
        "TNut_hammer_M3",
        "Screw_BHCS_M3x8",
        "TNut_hammer_M3",
        "Screw_BHCS_M3x8",
        "TNut_hammer_M3",
        "Screw_BHCS_M3x8",
        "TNut_hammer_M3",
        "Screw_BHCS_M3x8",
        "TNut_hammer_M3",
        "Screw_BHCS_M3x8",
        "TNut_hammer_M3",
    )
    * 2,
    # 123
    "linear_20_joint": ("XyJointRight",)
    + ("Screw_FHCS_M3x10",) * 4
    + ("XyJointLeft",)
    + ("Screw_FHCS_M3x10",) * 4,
    # 133
    "linear_30_x": ("Extrusion1020_185mm",) + ("TNut_standard_M5",) * 2,
    # 136
    "linear_31_x": ("Screw_FHCS_M5x12",) * 2,
    # 138
    "linear_32_x": ("Linear rail", "Carriage")
    + ("Screw_BHCS_M3x8", "TNut_hammer_M3") * 7,
    # 154
    "linear_40_idler_lj1": ("Ring",) * 2 + ("Pulley2GT20T", "Screw_SHOULDER_M4x20"),
    # 158
    "linear_41_idler_lj1": ("Nut",),
    # 159
    "linear_42_idler_lj2": ("Ring", "Pulley2GT20T", "Screw_SHOULDER_M4x10"),
    # 162
    "linear_43_idler_lj2": ("Nut",),
    # 163
    "linear_44_idler_rj1": ("Ring", "Pulley2GT20T", "Screw_SHOULDER_M4x10"),
    # 166
    "linear_45_idler_rj1": ("Nut",),
    # 167
    "linear_46_idler_rj2": ("Ring",) * 2 + ("Pulley2GT20T", "Screw_SHOULDER_M4x20"),
    # 171
    "linear_47_idler_rj2": ("Nut",),
    # 172
    "idler_10_lu": ("IdlerMountMotor",)
    + ("Ring", "Pulley2GT20T") * 3
    + ("Screw_SHOULDER_M4x20", "Screw_SHOULDER_M4x10", "Screw_BHCS_M5x10")
    + ("Nut",) * 3,
    # 185
    "idler_11_lu": (
        "FlatBracket",
        "TNut_hammer_M5",
        "Screw_BHCS_M5x10",
        "Screw_BHCS_M5x12",
    ),
    # 189
    "idler_20_ru": ("IdlerMountMotor",)
    + ("Ring",) * 2
    + ("Pulley2GT20T", "Ring") * 2
    + ("Pulley2GT20T",)
    + ("Screw_SHOULDER_M4x20",) * 2
    + ("Screw_BHCS_M5x10",)
    + ("Nut",) * 3,
    # 203
    "idler_21_ru": (
        "FlatBracket",
        "TNut_hammer_M5",
        "Screw_BHCS_M5x10",
        "Screw_BHCS_M5x12",
    ),
    # 207
    "idler_30_ld": (
        "IdlerMountFront",
        "Ring",
        "Pulley2GT20T",
        "Screw_SHOULDER_M4x10",
        "Screw_BHCS_M5x10",
        "Nut",
    ),
    # 213
    "idler_40_rd": ("IdlerMountFront",)
    + ("Ring",) * 2
    + ("Pulley2GT20T", "Screw_SHOULDER_M4x20", "Screw_BHCS_M5x10", "Nut"),
    # 220
    "motor_10_bracket": ("Nema17Motor", "MotorBracket")
    + ("Screw_BHCS_M3x6",) * 4
    + ("Screw_BHCS_M5x16",) * 2
    + ("Ring",) * 2,
    # 230
    "motor_20_bracket": ("Nema17Motor", "MotorBracket")
    + ("Screw_BHCS_M3x6",) * 4
    + ("Screw_BHCS_M5x20",) * 2
    + ("Ring",) * 2,
    # 240
    "motor_30_pulley": ("Motor pulley", "Grub screw", "Grub screw") * 2,
    # 246
    "belt_20_clamp": ("BeltClamp",) + ("Screw_BHCS_M3x8",) * 4,
    # 251
    "belt_10_motor_a": ("Belt",),
    # 252
    "belt_30_motor_b": ("Belt",),
    # 253
    "tapz_10_solenoid_tip": ("Solenoid body", "Spring", "Bushing", "Tip"),
    # 257
    "tapz_11_solenoid_attach": ("SolenoidMount",) + ("Screw_BHCS_M3x6",) * 2,
    # 260
    "tapz_20_solenoid_mount": ("Screw_BHCS_M3x8",) * 4
    + ("Nut",) * 4
    + ("Screw_FHCS_M3x10",) * 2
    + ("Nut",) * 2,
    # 272
    "camera_10_bracket": (
        "CornerBracket",
        "Screw_BHCS_M5x10",
        "TNut_hammer_M5",
        "Screw_SHCS_1/4-20x16",
        "Nut",
    ),
    # 277
    "camera_20_gooseneck": ("neck", "male_stud", "female_socket"),
    # 280
    "camera_30_mount": ("body", "lens_glass"),
    # 282
    "board_10_holder_tnut": ("PcbHolder",)
    + ("Screw_FHCS_M5x12",) * 2
    + ("TNut_hammer_M5",) * 2,
    # 287
    "board_30_pcb": ("pcb", "X-Motor", "Y1-Motor", "Y2-Motor", "Z-Motor")
    + ("driver_slot", "driver_slot", "dip3") * 3
    + ("esp32", "dc_input", "usb_pc", "spindle")
    + ("cap",) * 5
    + ("Screw_BHCS_M3x10",) * 4
    + ("Nut",) * 4,
    # 318
    "board_31_tube_tnut": ("TubeHolder",)
    + ("Screw_FHCS_M5x12",) * 2
    + ("TNut_hammer_M5",) * 2,
    # 323
    "board_40_teflon": ("Teflon",),
    # 324
    "wire_10_tmc2209": ("carrier", "pad", "plastic", "pins", "solder") * 2,
}

CAD_CHANNELS = tuple(
    (step, label) for step, labels in _LAYOUT.items() for label in labels
)

# More descriptive names in the Blender outliner. These never select geometry.
_LABELS = {
    "PhoneBed": "Phone bed",
    "Linear rail": "MGN9H rail",
    "Carriage": "MGN9H carriage",
    "Pulley2GT20T": "GT2 idler",
    "Screw_SHOULDER_M4x20": "Shoulder screw M4 × 20",
    "Screw_SHOULDER_M4x10": "Shoulder screw M4 × 10",
    "Nema17Motor": "NEMA 17",
    "Belt": "GT2 envelope",
    "Spring": "Return spring",
    "Tip": "Conductive stylus",
    "neck": "Gooseneck",
    "male_stud": "1/4″ camera stud",
    "female_socket": "1/4″ socket",
    "body": "Camera shell",
    "lens_glass": "Front element",
    "pcb": "MKS DLC32 V2.1",
    "Teflon": "PTFE support",
    "carrier": "TMC2209",
}


def _cad_names() -> list[str]:
    counts: Counter[str] = Counter()
    result = []
    for _, label in CAD_CHANNELS:
        name = _LABELS.get(label, label.replace("_", " "))
        i = counts[name]
        result.append(f"{name}.{i:03d}" if i else name)
        counts[name] += 1
    return result


def _series(name: str, first: int, last: int) -> tuple[str, ...]:
    return tuple(name if i == 0 else f"{name}.{i:03}" for i in range(first, last + 1))


# Keep these unused slots so motion channels above them keep their indices.
RESERVED = {343, 344, 423, 424, 431}
NAMES = (
    *_cad_names(),
    "GT2  /  A  ·  6 mm",  # 334
    "GT2  /  B  ·  6 mm",  # 335
    "Coil  ·  laser mark",  # 336
    "NEMA A  ·  Laminations",  # 337
    "NEMA A  ·  Label",  # 338
    "NEMA A  ·  Ratings",  # 339
    "NEMA A  ·  Plate",  # 340
    "NEMA B  ·  Laminations",  # 341
    "NEMA A  ·  Frame size",  # 342
    "GT2  /  A  ·  Pitch stamp",  # 343
    "GT2  /  B  ·  Pitch stamp",  # 344
    "Gooseneck   ·   Flexible jacket",  # 345
    "Swivel   ·   Stud seat",  # 346
    "Swivel   ·   Ferrule",  # 347
    "Arm   ·   Collar",  # 348
    "Webcam   ·   Shell seam",  # 349
    "Webcam   ·   Face trim",  # 350
    "Webcam   ·   Lens trim",  # 351
    "Webcam   ·   Lens barrel",  # 352
    "Webcam   ·   Focus ring",  # 353
    "Webcam   ·   Coated lens",  # 354
    "Webcam   ·   Optical baffle",  # 355
    "Webcam   ·   Aperture",  # 356
    *_series("Webcam   ·   Microphone", 0, 5),  # 357–362
    "Webcam   ·   Indicator",  # 363
    "Webcam   ·   Front clip",  # 364
    "Webcam   ·   Inner liner",  # 365
    "Webcam   ·   Back clip",  # 366
    "Webcam   ·   Mounting pad",  # 367
    "Webcam   ·   Neck bezel",  # 368
    *_series("Webcam   ·   Clip hinge", 0, 1),  # 369–370
    *_series("USB   ·   Boot", 0, 4),  # 371–375
    "USB   ·   Camera lead",  # 376
    *_series("USB   ·   Arm tie", 0, 1),  # 377–378
    "USB   ·   Type A grip",  # 379
    "USB   ·   Plug",  # 380
    "USB   ·   Contacts",  # 381
    "USB   ·   Strain relief",  # 382
    "Print • 100 35V",  # 383
    "Print • 220 16V",  # 384
    "Print • 100 35V.001",  # 385
    "Print • RESET",  # 386
    "Print • SD",  # 387
    "Print • SWITCH",  # 388
    "Print • ESP32-WROOM-32",  # 389
    "Print • 2.4 GHz   Wi-Fi  +  BT",  # 390
    "Print • ESP32",  # 391
    "Print • 150",  # 392
    "Print • X-MOTOR",  # 393
    "Print • Y1-MOTOR",  # 394
    "Print • Y2-MOTOR",  # 395
    "Print • Z-MOTOR",  # 396
    "Print • MKS",  # 397
    "Print • DLC32",  # 398
    "Print • 3V3",  # 399
    *_series("Print • 1   2   3", 0, 2),  # 400–402
    "Print • AUX",  # 403
    "Print • GND",  # 404
    "Print • IO",  # 405
    "Print • SPINDLE",  # 406
    "Print • X  STEP",  # 407
    "Print • Y  STEP",  # 408
    "Print • Z  STEP",  # 409
    "Heatsink • X",  # 410
    "Heatsink • Y1",  # 411
    "DIP switch rockers",  # 412
    "Aluminum capacitor lids",  # 413
    "Plated lands and PCB vias",  # 414
    "Auxiliary connectors",  # 415
    "Input fuse and switch pads",  # 416
    "Plated RF module leads",  # 417
    "Integrated circuits",  # 418
    "Surface mount banks",  # 419
    "Masked copper traces",  # 420
    "Small signal parts",  # 421
    "Power indicator",  # 422
    "Stylus • Coil A ferrule",  # 423
    "Stylus • Coil B ferrule",  # 424
    "Stylus • Spiral wrap",  # 425
    "Stylus • Coil A lead",  # 426
    "Stylus • Coil B lead",  # 427
    "Stylus • Housing ground",  # 428
    "Stylus • Housing contact",  # 429
    "Stylus • Free ground end",  # 430
    "Stylus • Coil lead wrap",  # 431
    "Motor A • PH plug",  # 432
    "Motor A • PH contacts",  # 433
    "Motor A • Y1 plug",  # 434
    "Motor A • Y1 contacts",  # 435
    "Motor A • Y1 · Black",  # 436
    "Motor A • Y1 · Green",  # 437
    "Motor A • Y1 · Blue",  # 438
    "Motor A • Y1 · Red",  # 439
    "Motor B • PH plug",  # 440
    "Motor B • PH contacts",  # 441
    "Motor B • X plug",  # 442
    "Motor B • X contacts",  # 443
    "Motor B • X · Black",  # 444
    "Motor B • X · Green",  # 445
    "Motor B • X · Blue",  # 446
    "Motor B • X · Red",  # 447
    "Idler   ·   Outer race",  # 448
    "Idler   ·   Dust shield",  # 449
    "Idler   ·   Seal line",  # 450
    "Idler   ·   Inner race",  # 451
    "Idler   ·   Outer race.001",  # 452
    "Idler   ·   Dust shield.001",  # 453
    "Idler   ·   Seal line.001",  # 454
    "Idler   ·   Inner race.001",  # 455
    "Idler   ·   Outer race.002",  # 456
    "Idler   ·   Dust shield.002",  # 457
    "Idler   ·   Seal line.002",  # 458
    "Idler   ·   Inner race.002",  # 459
    "Idler   ·   Outer race.003",  # 460
    "Idler   ·   Dust shield.003",  # 461
    "Idler   ·   Seal line.003",  # 462
    "Idler   ·   Inner race.003",  # 463
    "Idler   ·   Outer race.004",  # 464
    "Idler   ·   Dust shield.004",  # 465
    "Idler   ·   Seal line.004",  # 466
    "Idler   ·   Inner race.004",  # 467
    "Idler   ·   Outer race.005",  # 468
    "Idler   ·   Dust shield.005",  # 469
    "Idler   ·   Seal line.005",  # 470
    "Idler   ·   Inner race.005",  # 471
    "Idler   ·   Outer race.006",  # 472
    "Idler   ·   Dust shield.006",  # 473
    "Idler   ·   Seal line.006",  # 474
    "Idler   ·   Inner race.006",  # 475
    "Idler   ·   Outer race.007",  # 476
    "Idler   ·   Dust shield.007",  # 477
    "Idler   ·   Seal line.007",  # 478
    "Idler   ·   Inner race.007",  # 479
    "Idler   ·   Outer race.008",  # 480
    "Idler   ·   Dust shield.008",  # 481
    "Idler   ·   Seal line.008",  # 482
    "Idler   ·   Inner race.008",  # 483
    "Idler   ·   Outer race.009",  # 484
    "Idler   ·   Dust shield.009",  # 485
    "Idler   ·   Seal line.009",  # 486
    "Idler   ·   Inner race.009",  # 487
)
