import pytest
from economi.utils import CfgNode as CN


def test_cfgnode_creation():
    """Test basic CfgNode creation."""
    config = CN()
    config.param1 = 10
    config.param2 = 'test'

    assert config.param1 == 10
    assert config.param2 == 'test'


def test_cfgnode_nested():
    """Test nested CfgNode structures."""
    config = CN()
    config.model = CN()
    config.model.d_model = 128
    config.model.nhead = 8
    config.trainer = CN()
    config.trainer.lr = 0.001

    assert config.model.d_model == 128
    assert config.model.nhead == 8
    assert config.trainer.lr == 0.001


def test_cfgnode_merge_from_dict():
    """Test merging from dictionary."""
    base_config = CN()
    base_config.param1 = 10
    base_config.param2 = 'base'
    base_config.nested = CN()
    base_config.nested.value = 100

    override_dict = {
        'param2': 'override',
        'nested': {'value': 200}
    }

    # Merge dictionary into config
    base_config.merge_from_dict(override_dict)

    assert base_config.param1 == 10  # Unchanged
    assert base_config.param2 == 'override'  # Overridden
    assert base_config.nested.value == 200  # Nested override


def test_cfgnode_to_dict():
    """Test converting CfgNode to dictionary."""
    config = CN()
    config.param1 = 10
    config.param2 = 'test'
    config.nested = CN()
    config.nested.value = 100

    # Convert to dict
    config_dict = config.to_dict()

    assert config_dict['param1'] == 10
    assert config_dict['param2'] == 'test'
    assert config_dict['nested']['value'] == 100


def test_cfgnode_merge_from_args():
    """Test merging from command-line style arguments."""
    config = CN()
    config.param1 = 10
    config.param2 = 20
    config.nested = CN()
    config.nested.value = 100

    # Merge from args (simulates command-line args)
    config.merge_from_args(['--param1=50', '--nested.value=200'])

    assert config.param1 == 50
    assert config.nested.value == 200


def test_cfgnode_string_representation():
    """Test string representation of CfgNode."""
    config = CN()
    config.param1 = 10
    config.param2 = 'test'

    str_repr = str(config)

    assert 'param1' in str_repr
    assert 'param2' in str_repr
    assert '10' in str_repr
    assert 'test' in str_repr


def test_cfgnode_attribute_access():
    """Test attribute access."""
    config = CN()
    config.param = 10

    # Attribute access should work
    assert config.param == 10

    # Setting should work
    config.param = 20
    assert config.param == 20


def test_cfgnode_missing_attribute():
    """Test that accessing missing attribute raises AttributeError."""
    config = CN()

    with pytest.raises(AttributeError):
        _ = config.nonexistent_param


def test_cfgnode_dict_to_cfgnode_conversion():
    """Test that dicts are automatically converted to CfgNode."""
    config = CN()
    config.model = {'d_model': 128, 'nhead': 8}

    # Should be automatically converted to CfgNode
    assert isinstance(config.model, CN)
    assert config.model.d_model == 128
    assert config.model.nhead == 8


def test_cfgnode_nested_merge():
    """Test nested merging preserves existing structure."""
    config = CN()
    config.model = CN()
    config.model.d_model = 128
    config.model.nhead = 8

    # Merge only changes d_model
    config.merge_from_dict({'model': {'d_model': 256}})

    assert config.model.d_model == 256
    assert config.model.nhead == 8  # Preserved


def test_cfgnode_with_kwargs():
    """Test creating CfgNode with kwargs."""
    config = CN(param1=10, param2='test')

    assert config.param1 == 10
    assert config.param2 == 'test'
