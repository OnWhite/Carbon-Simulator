"""Settings that must differ between training and evaluation."""
import copy


def evaluation_env_config(train_env_config):
    """Copy of the RLlib env config that charges the full labour cost.

    During training the labour cost warms up over many episodes. That counter
    lives in the environment, so a fresh evaluation environment would restart
    it and treat labour as almost free. A warm-up constant of 0 turns it off.
    """
    config = copy.deepcopy(dict(train_env_config))
    config["env_config_dict"]["energy_warmup_constant"] = 0
    return config
