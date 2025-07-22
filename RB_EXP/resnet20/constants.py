import torch


# ufix(1, -1)
UFIX_1_1 = torch.tensor(
    [
        0.0,
        0.5,
        1.0,
        1.5,
        2.0,
        2.5,
        3.0,
        3.5,
    ]
)

# LNS(2, 1, -1)
BASE_2 = 2.0
NEGATIVE_LNS_2_1_1 = -torch.pow(BASE_2, -UFIX_1_1)
POSITIVE_LNS_2_1_1 = torch.pow(BASE_2, -UFIX_1_1)
LNS_2_1_1, _ = torch.sort(
    torch.cat((NEGATIVE_LNS_2_1_1, torch.zeros(1), POSITIVE_LNS_2_1_1))
)

# LNS Neuron (1, -1), (-1, -6)
# LNS1(4.5198, 1, -1)
OPTIMAL_BASE = 4.5198
NEGATIVE_LNS_OPTB_1_1 = -torch.pow(OPTIMAL_BASE, -UFIX_1_1)
POSITIVE_LNS_OPTB_1_1 = torch.pow(OPTIMAL_BASE, -UFIX_1_1)
LNS_OPTB_1_1, _ = torch.sort(
    torch.cat((NEGATIVE_LNS_OPTB_1_1, torch.zeros(1), POSITIVE_LNS_OPTB_1_1))
)

# Scaled LNS(2, 1, -1)
SCALED_LNS_2_1_1 = 0.5 * LNS_2_1_1

# CUSTOM
CUSTOM_1 = torch.tensor(
    [
        -0.8,
        -0.4,
        -0.2,
        -0.1,
        -0.075,
        -0.050,
        -0.025,
        0,
        0.025,
        0.050,
        0.075,
        0.1,
        0.2,
        0.4,
        0.8,
    ]
)


NICE_GAUSSIAN = torch.tensor(
    [
        -2.0,
        -1.6,
        -1.25,
        -0.9,
        -0.6,
        -0.4,
        -0.2,
        -0.1,
        0,
        0.1,
        0.2,
        0.4,
        0.6,
        0.9,
        1.25,
        1.6,
    ]
)
