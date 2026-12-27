"""The main muscles of one side of the body, in numbers.

name: strongest pull (N), length of its fibres at their best (m), their angle to the tendon (rad), where the meat lies along the way (from, to), way

The way goes from one hold to the next:
    thigh .3 .02 .01     at this part of the thigh (0 its beginning, 1 the next joint), metres outwards, metres ahead
    thigh/shin 0 0 .045  at the joint between the two: metres along, outwards, ahead. It turns half as far as the joint: over the knee cap, over the shoulder
    hips/chest/spine .5 .03 .2 on the trunk: how high (0 between the hips, 1 where the neck begins), metres outwards, how deep (0 back, 1 front)
    head x y z           metres from the hole of the ear: outwards, up, ahead
    foot .4 -.02 .01     on the foot (0 below the ankle, 1 the toes): metres outwards, up; at 0 the last number is ahead, so the heel is negative
On an arm "outwards" is up when the arms are level with palms down. All metres are those of a person of 1.70 m.

Where the numbers come from (facts, not text, were taken over):
    legs    Rajagopal et al. 2016, doi 10.1109/TBME.2016.2586891: pull, fibres and angles of the model Rajagopal2016.osim; 75 kg
    arms    Holzbaur et al. 2007, doi 10.1016/j.jbiomech.2006.11.011, table 2: cross-section and volume, mean of 5 women and 5 men.
            Pull = cross-section x TENSION; fibres = volume / cross-section
    trunk   lumbar model of M. Christophy, University of California, Berkeley, table 4.1, which compares it with Marras et al. 2001: cross-section x TENSION; fibres are our own estimate
    neck    Roos et al. 2020, doi 10.1371/journal.pone.0219954, CC BY: mean of its women's and men's model
The ways and where the meat lies are our own, measured against published lever arms in tests/test_muscles.py."""

import numpy as np

TENSION = 60.0  # N/cm2, as in the model of the legs; published values go from 22.5 to 100 (Christophy, table 4.2)
_arm = lambda cm2, cm3: (cm2 * TENSION, cm3 / cm2 / 100)
_trunk = lambda mm2: mm2 / 100 * TENSION
_neck = lambda *pairs: 0.5 * sum(m + f for m, f in pairs)


def _share(whole, part):
    return whole[0] * part, whole[1]


DELTOID, PEC, LAT, TRICEPS, BICEPS = _arm(25.0, 380.5), _arm(15.9, 290.0), _arm(13.9, 262.3), _arm(40.0, 372.1), _arm(8.2, 143.7)

TABLE = [
    # ---- shoulder and arm ----
    ("deltoid front", *_share(DELTOID, 0.36), 0.38, (0.12, 0.85), "chest .915 .115 .62 > chest/upper_arm .005 .016 .040 > upper_arm .48 .012 .008"),
    ("deltoid middle", *_share(DELTOID, 0.40), 0.26, (0.10, 0.85), "chest .955 .150 .42 > chest/upper_arm .012 .042 0 > upper_arm .50 .014 0"),
    ("deltoid back", *_share(DELTOID, 0.24), 0.31, (0.12, 0.85), "chest .90 .110 .16 > chest/upper_arm .005 .008 -.040 > upper_arm .48 .010 -.008"),
    ("pectoralis upper", *_share(PEC, 0.32), 0.30, (0.05, 0.78), "chest .895 .035 .80 > chest .86 .115 .74 > upper_arm .20 -.004 .014"),
    ("pectoralis lower", *_share(PEC, 0.68), 0.44, (0.05, 0.78), "chest .68 .025 .90 > chest .76 .115 .74 > upper_arm .24 -.006 .013"),
    ("latissimus", *LAT, 0.40, (0.18, 0.85), "spine .36 .02 .06 > chest .56 .125 .16 > chest .76 .148 .20 > upper_arm .14 -.012 .004"),
    ("teres major", *_arm(2.5, 32.7), 0.28, (0.05, 0.80), "chest .66 .105 .08 > chest .76 .140 .16 > upper_arm .17 -.013 -.002"),
    ("supraspinatus", *_arm(4.8, 50.0), 0.12, (0.05, 0.75), "chest .925 .070 .16 > chest .950 .125 .28 > chest/upper_arm 0 .024 0 > upper_arm .05 .024 .004"),
    ("infraspinatus", *_arm(15.6, 146.6), 0.33, (0.05, 0.80), "chest .77 .080 .06 > chest .85 .125 .14 > upper_arm .05 .008 -.026"),
    ("subscapularis", *_arm(14.1, 164.5), 0.35, (0.05, 0.80), "chest .77 .085 .18 > chest .84 .125 .34 > upper_arm .05 -.006 .024"),
    ("coracobrachialis", *_arm(2.4, 25.2), 0.47, (0.15, 0.95), "chest .865 .130 .62 > upper_arm .46 -.012 .008"),
    ("trapezius", _neck((411.8, 327.8), (155.9, 122.3)), 0.10, 0.0, (0.08, 0.92), "head -.040 .010 -.075 > chest 1.0 .055 .16 > chest .955 .125 .26"),
    ("biceps", *BICEPS, 0.0, (0.26, 0.86), "chest .905 .150 .56 > chest/upper_arm .010 .012 .024 > upper_arm .55 -.002 .028 > upper_arm/forearm .000 -.004 .030 > forearm .17 -.004 .009"),
    ("brachialis", *_arm(14.4, 143.7), 0.0, (0.05, 0.86), "upper_arm .48 0 .014 > upper_arm/forearm 0 0 .021 > forearm .09 -.002 .012"),
    ("brachioradialis", *_arm(3.9, 65.1), 0.0, (0.02, 0.55), "upper_arm .72 .010 .010 > upper_arm/forearm .000 .012 .034 > forearm .45 .003 .020 > forearm .94 .000 .018"),
    ("triceps long", *_share(TRICEPS, 0.30), 0.21, (0.12, 0.74), "chest .84 .140 .22 > upper_arm .45 -.006 -.024 > upper_arm/forearm 0 0 -.023 > forearm .06 0 -.014"),
    ("triceps short", *_share(TRICEPS, 0.70), 0.16, (0.02, 0.72), "upper_arm .28 .006 -.013 > upper_arm .60 .006 -.026 > upper_arm/forearm 0 0 -.023 > forearm .06 0 -.014"),
    ("pronator teres", *_arm(6.5, 38.4), 0.17, (0.05, 0.85), "upper_arm .95 -.030 .004 > upper_arm/forearm .020 -.018 .020 > forearm .42 .010 .016"),
    ("supinator", *_arm(2.3, 19.7), 0.0, (0.05, 0.90), "upper_arm .98 .020 -.010 > forearm .12 .016 -.012 > forearm .26 .012 .014"),
    ("wrist benders", *_arm(11.9, 81.9), 0.14, (0.02, 0.52), "upper_arm .97 -.034 0 > forearm .30 -.030 .004 > forearm .82 -.018 .003 > forearm/hand 0 -.015 .004 > hand .35 -.010 .004"),
    ("finger benders", *_arm(18.2, 182.9), 0.12, (0.03, 0.60), "upper_arm 1.0 -.028 -.004 > forearm .35 -.020 0 > forearm .85 -.012 0 > forearm/hand 0 -.011 0 > hand .70 -.010 0"),
    ("wrist stretchers", *_arm(7.5, 76.1), 0.10, (0.02, 0.48), "upper_arm .92 .024 .006 > forearm .28 .024 .008 > forearm .85 .015 .004 > forearm/hand 0 .014 .004 > hand .35 .010 .004"),
    ("finger stretchers", *_arm(6.1, 50.8), 0.05, (0.03, 0.55), "upper_arm .97 .024 -.008 > forearm .35 .022 -.010 > forearm .88 .014 -.004 > forearm/hand 0 .013 -.003 > hand .70 .010 0"),
    # ---- trunk ----
    ("rectus abdominis", _trunk(567), 0.29, 0.0, (0.04, 0.96), "hips .055 .020 .90 > spine .30 .038 .95 > chest .55 .055 .92"),
    ("external oblique", _trunk(1575), 0.12, 0.0, (0.08, 0.92), "chest .56 .115 .55 > spine .34 .122 .66 > hips .10 .055 .90"),
    ("internal oblique", _trunk(1345), 0.10, 0.0, (0.08, 0.92), "hips .19 .115 .40 > spine .30 .118 .62 > chest .50 .070 .88"),
    ("back long", _trunk(1608), 0.12, 0.22, (0.05, 0.95), "hips .10 .025 .08 > spine .32 .030 .08 > chest .70 .035 .09 > chest .90 .035 .10"),
    ("back outer", _trunk(1180), 0.11, 0.24, (0.05, 0.95), "hips .15 .055 .10 > spine .34 .062 .11 > chest .62 .075 .10 > chest .86 .070 .11"),
    ("multifidus", _trunk(1058), 0.06, 0.0, (0.05, 0.95), "hips .10 .015 .12 > spine .38 .014 .12"),
    ("quadratus lumborum", _trunk(434), 0.09, 0.0, (0.05, 0.95), "hips .19 .075 .28 > chest .42 .055 .26"),
    # between the ribs; they only do something on a skeleton that bends inside the rib cage. Cross-section: our estimate, 6 mm thick
    ("intercostals front", _trunk(400), 0.05, 0.3, (0.05, 0.95), "spine .60 .075 .84 > chest .84 .060 .80"),
    ("intercostals side", _trunk(500), 0.05, 0.3, (0.05, 0.95), "spine .60 .130 .45 > chest .84 .115 .42"),
    ("neck to back", _neck((126.5, 102.5), (17.4, 9.7), (22.8, 17.6), (18.7, 14.0)), 0.07, 0.0, (0.05, 0.95), "chest .82 .020 .10 > chest/neck 0 .018 -.026 > neck .70 .014 -.022"),
    # ---- neck ----
    ("sternocleidomastoid", _neck((221.6, 88.4), (123.3, 44.5), (123.3, 43.0)), 0.13, 0.0, (0.10, 0.90), "chest .915 .018 .84 > neck .35 .040 .030 > head -.018 -.022 -.012"),
    ("scalenes", _neck((74.1, 65.2), (77.8, 60.2), (43.5, 37.3)), 0.055, 0.0, (0.05, 0.95), "chest .945 .050 .50 > neck .55 .026 .004"),
    ("splenius", _neck((65.0, 44.1), (62.8, 48.4), (59.2, 29.8)), 0.095, 0.0, (0.05, 0.95), "chest .90 .010 .06 > neck .30 .025 -.034 > head -.022 -.012 -.035"),
    ("semispinalis", _neck((108.3, 74.8), (119.9, 77.2)), 0.085, 0.0, (0.05, 0.95), "chest .88 .022 .12 > neck .30 .018 -.036 > head -.055 -.004 -.068"),
    ("levator scapulae", _neck((129.0, 99.5)), 0.11, 0.0, (0.05, 0.95), "chest .88 .070 .10 > neck .75 .024 -.008"),
    ("deep neck benders", _neck((123.6, 50.8), (41.2, 19.2), (41.2, 20.4), (41.2, 11.8)), 0.07, 0.0, (0.05, 0.95), "chest .93 .008 .50 > neck .50 .008 .016 > head -.060 -.010 -.002"),
    # ---- hip and thigh ----
    ("iliopsoas", 1021.1 + 1426.8, 0.112, 0.25, (0.05, 0.80), "spine .22 .035 .38 > hips .07 .070 .66 > hips/thigh .000 -.004 .038 > thigh .13 -.020 .002"),
    ("gluteus maximus upper", 983.8 + 0.5 * 1406.0, 0.152, 0.36, (0.05, 0.85), "hips .15 .045 .08 > hips/thigh -.020 .016 -.058 > thigh .17 .028 -.014"),
    ("gluteus maximus lower", 947.8 + 0.5 * 1406.0, 0.162, 0.375, (0.05, 0.85), "hips .03 .025 .08 > hips/thigh .035 -.004 -.066 > thigh .30 .020 -.012"),
    ("gluteus medius front", 1093.5 + 374.0, 0.072, 0.30, (0.05, 0.85), "hips .19 .115 .55 > hips/thigh -.010 .052 .012 > thigh .025 .060 .004"),
    ("gluteus medius back", 765.1 + 871.2 + 394.8 + 446.8, 0.066, 0.27, (0.05, 0.85), "hips .19 .085 .22 > hips/thigh -.010 .048 -.016 > thigh .025 .060 -.004"),
    ("tensor fasciae latae", 411.2, 0.095, 0.05, (0.02, 0.28), "hips .16 .125 .74 > hips/thigh 0 .052 .032 > thigh .30 .055 .012 > thigh/shin 0 .040 .006 > shin .05 .032 .012"),
    ("sartorius", 249.4, 0.403, 0.026, (0.02, 0.92), "hips .15 .120 .80 > hips/thigh -.010 .015 .054 > thigh .20 -.005 .060 > thigh .70 -.050 .012 > thigh/shin 0 -.042 -.016 > shin .10 -.018 .020"),
    ("rectus femoris", 2191.7, 0.076, 0.217, (0.10, 0.76), "hips .10 .100 .76 > hips/thigh .000 .008 .044 > thigh .45 .004 .050 > thigh/shin -.010 0 .046 > shin .11 0 .038"),
    ("vastus lateralis", 5148.8, 0.099, 0.253, (0.02, 0.76), "thigh .15 .030 .004 > thigh .55 .036 .026 > thigh/shin -.010 .010 .045 > shin .11 0 .038"),
    ("vastus medialis", 2747.8, 0.097, 0.422, (0.05, 0.84), "thigh .30 -.014 .014 > thigh .72 -.030 .026 > thigh/shin -.010 -.012 .045 > shin .11 0 .038"),
    ("vastus intermedius", 1697.4, 0.099, 0.063, (0.05, 0.76), "thigh .20 .004 .018 > thigh .60 .002 .032 > thigh/shin -.010 0 .045 > shin .11 0 .038"),
    ("biceps femoris long", 1313.2, 0.098, 0.176, (0.10, 0.74), "hips -.055 .062 .18 > thigh .50 .014 -.034 > thigh/shin .000 .034 -.030 > shin .11 .036 -.014"),
    ("biceps femoris short", 557.1, 0.110, 0.264, (0.05, 0.75), "thigh .50 .010 -.014 > thigh/shin .000 .034 -.028 > shin .11 .036 -.014"),
    ("semitendinosus", 591.3, 0.193, 0.241, (0.04, 0.58), "hips -.055 .058 .18 > thigh .50 -.010 -.042 > thigh/shin .000 -.030 -.038 > shin .16 -.016 .010"),
    ("semimembranosus", 2201.0, 0.069, 0.255, (0.25, 0.90), "hips -.050 .062 .20 > thigh .55 -.018 -.034 > thigh/shin .000 -.028 -.030 > shin .10 -.026 -.012"),
    ("adductor longus", 916.8 + 625.8, 0.106, 0.13, (0.05, 0.85), "hips -.010 .022 .72 > thigh .40 -.004 .000"),
    ("adductor magnus", 4 * 597.3, 0.144, 0.22, (0.05, 0.85), "hips -.060 .036 .32 > thigh .50 -.002 -.010"),
    ("gracilis", 281.3, 0.228, 0.172, (0.03, 0.62), "hips -.030 .014 .62 > thigh .60 -.052 -.008 > thigh/shin 0 -.036 -.028 > shin .16 -.018 .012"),
    ("deep hip turners", 1029.8, 0.026, 0.17, (0.05, 0.85), "hips .06 .030 .16 > hips/thigh -.012 .020 -.034 > thigh .02 .050 -.010"),
    # ---- shin ----
    ("gastrocnemius inner", 3115.5, 0.051, 0.166, (0.08, 0.50), "thigh .955 -.018 -.022 > thigh/shin .015 -.020 -.032 > shin .30 -.020 -.046 > shin .80 -.002 -.040 > foot 0 0 -.046"),
    ("gastrocnemius outer", 1575.1, 0.059, 0.210, (0.08, 0.46), "thigh .955 .020 -.022 > thigh/shin .015 .020 -.032 > shin .28 .020 -.044 > shin .80 .002 -.040 > foot 0 0 -.046"),
    ("soleus", 6194.8, 0.044, 0.381, (0.02, 0.72), "shin .12 .008 -.012 > shin .45 0 -.036 > shin .80 0 -.039 > foot 0 0 -.046"),
    ("tibialis anterior", 1227.5, 0.068, 0.195, (0.02, 0.64), "shin .10 .022 .022 > shin .45 .020 .028 > shin/foot -.010 -.008 .038 > foot .38 -.022 .002"),
    ("tibialis posterior", 1730.2, 0.038, 0.227, (0.05, 0.62), "shin .22 .002 -.008 > shin .85 -.018 -.014 > shin/foot .006 -.027 -.012 > foot .18 -.030 -.032"),
    ("peroneals", 521.2 + 1115.4, 0.049, 0.235, (0.02, 0.60), "shin .12 .036 .000 > shin .55 .036 -.004 > shin/foot .004 .036 -.010 > foot .10 .032 -.040"),
    ("toe stretchers", 603.5 + 285.9, 0.071, 0.211, (0.05, 0.60), "shin .16 .028 .014 > shin .55 .022 .020 > shin/foot -.008 .004 .036 > foot .90 .004 .010"),
    ("toe benders", 423.2 + 907.8, 0.050, 0.247, (0.05, 0.65), "shin .30 .008 -.018 > shin .88 -.012 -.020 > shin/foot .008 -.018 -.020 > foot .90 -.006 -.008"),
]  # fmt: skip

# How thick the meat is at rest and at full pull while the joint is held where it is, in mm: ultrasound on people, means.
#   gastrocnemius, soleus   Maganaris et al. 1998, PMC2231202: 6 men, foot at a right angle
#   rectus femoris          Chauhan et al. 2013, doi 10.1186/2193-1801-2-548: 15 men who play football, knee bent by 75 degrees
#   biceps femoris          Lin et al. 2024, doi 10.3389/fphys.2024.1506553: 50 women
#   gluteus maximus         Jeong et al. 2017, Phys Ther Rehabil Sci 6:7-13: 22 men, leg lifted behind; mean of two examiners
#   biceps                  Hahn et al. 2017, doi 10.14474/ptrs.2017.6.3.152: 13 women and 23 men, elbow at a right angle. Only the gain is used,
#                           5.4 mm: at rest it says 6 mm, which cannot be the whole muscle
#   brachialis              doi 10.1152/japplphysiol.01058.2007: 10 people, from the beginning to the end of a long pull at a fifth of their strength
# The other heads of the thigh are taken to gain as much as the one that was measured. Muscles that are not here only get thicker as they get shorter
THICK = {
    "gastrocnemius inner": (17.1, 16.9),
    "gastrocnemius outer": (15.2, 22.0),
    "soleus": (15.1, 21.0),
    "rectus femoris": (28.8, 33.9),
    "vastus lateralis": (28.8, 33.9),
    "vastus medialis": (28.8, 33.9),
    "biceps femoris long": (26.2, 30.9),
    "semitendinosus": (26.2, 30.9),
    "gluteus maximus upper": (23.8, 30.5),
    "gluteus maximus lower": (23.8, 30.5),
    "biceps": (28.0, 33.4),
    "brachialis": (27.7, 30.9),
}

# cords that stand out under the skin when they are pulled: muscle, from which hold to which, how thick (m), name
CORDS = [
    ("wrist benders", 2, 4, 0.0042, "wrist"),
    ("finger benders", 2, 3, 0.0036, "wrist"),
    ("finger stretchers", 2, 4, 0.0034, "back of the hand"),
    ("sternocleidomastoid", 0, 1, 0.0058, "neck"),
    ("semitendinosus", 1, 3, 0.0048, "back of the knee"),
    ("biceps femoris long", 1, 3, 0.0052, "back of the knee"),
    ("gastrocnemius inner", 2, 4, 0.0060, "heel"),
    ("soleus", 1, 3, 0.0060, "heel"),
    ("tibialis anterior", 1, 3, 0.0046, "front of the ankle"),
    ("rectus femoris", 3, 4, 0.0048, "below the knee cap"),
    ("biceps", 3, 4, 0.0044, "bend of the elbow"),
]


def read(way):
    """'thigh .3 .02 .01 > shin ...' -> [(part, joint or None, three numbers), ...]"""
    out = []
    for hold in way.split(">"):
        name, *v = hold.split()
        a, _, b = name.partition("/")
        out.append((a, b or None, np.array([float(x) for x in v])))
    return out
