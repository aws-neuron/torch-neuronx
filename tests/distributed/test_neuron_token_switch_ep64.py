"""Run the Neuron TokenSwitch API and accuracy tests with 64 ranks."""

import os

import torch
from torch.testing._internal.common_distributed import MultiProcContinuousTest

from . import test_neuron_token_switch_api as api
from . import test_neuron_token_switch_hardware as hardware

# The trn2 CI node excludes this file. The trn3 node runs it with one worker that gets all 64 cores.
pytestmark = api.requires_trn3


class TokenSwitchNeuronEP64Test(api.TokenSwitchNeuronTest, MultiProcContinuousTest):
    __test__ = True
    poison_pill = False

    @classmethod
    def _get_world_size(cls, device_type):
        return 64

    @classmethod
    def _init_pg(cls, rank, world_size, rdvz_file):
        os.environ["RANK"] = str(rank)
        os.environ["WORLD_SIZE"] = str(world_size)
        os.environ["LOCAL_RANK"] = str(rank)
        os.environ["LOCAL_WORLD_SIZE"] = str(world_size)
        super()._init_pg(rank, world_size, rdvz_file)

    @property
    def device(self):
        return torch.device("neuron", self.rank)


class TestNeuronTokenSwitchHardwareEP64(hardware.TestNeuronTokenSwitchHardware):
    @property
    def world_size(self):
        return 64
