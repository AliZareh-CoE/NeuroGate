"""Tests for CLI argument parsing."""
from __future__ import annotations

import pytest

from production.cli import parse_args


class TestParseArgs:
    """Tests for argument parsing."""

    def test_basic_dataset(self):
        args = parse_args(["olfactory"])
        assert args.dataset == "olfactory"
        assert args.epochs == 80
        assert args.batch_size == 64

    def test_all_core_flags(self):
        args = parse_args(["pfc_hpc", "-e", "10", "-b", "32", "--lr", "0.001",
                           "--seed", "123", "-o", "/tmp/out", "--folds", "0", "1"])
        assert args.dataset == "pfc_hpc"
        assert args.epochs == 10
        assert args.batch_size == 32
        assert args.lr == 0.001
        assert args.seed == 123
        assert args.output_dir == "/tmp/out"
        assert args.folds == [0, 1]

    def test_pfc_options(self):
        args = parse_args(["pfc_hpc", "--pfc-reverse", "--pfc-resample",
                           "--pfc-sliding-window", "--pfc-window-size", "1000"])
        assert args.pfc_reverse is True
        assert args.pfc_resample is True
        assert args.pfc_sliding_window is True
        assert args.pfc_window_size == 1000

    def test_dandi_options(self):
        args = parse_args(["dandi_movie", "--dandi-source-region", "amygdala",
                           "--dandi-target-region", "hippocampus"])
        assert args.dandi_source_region == "amygdala"
        assert args.dandi_target_region == "hippocampus"

    def test_ecog_options(self):
        args = parse_args(["ecog", "--ecog-experiment", "faceshouses",
                           "--ecog-channel-selection", "variance"])
        assert args.ecog_experiment == "faceshouses"
        assert args.ecog_channel_selection == "variance"

    def test_boran_options(self):
        args = parse_args(["boran_mtl", "--boran-min-channels", "8",
                           "--boran-exclude-soz"])
        assert args.boran_min_channels == 8
        assert args.boran_exclude_soz is True

    @pytest.mark.parametrize("dataset", [
        "olfactory", "pfc_hpc", "dandi_movie", "pcx1", "ecog", "boran_mtl",
        "pcx1_ob_inregion", "pcx1_pcx_inregion", "pfc_pfc_inregion", "pfc_ca1_inregion",
    ])
    def test_all_datasets_accepted(self, dataset):
        args = parse_args([dataset])
        assert args.dataset == dataset

    def test_unknown_dataset_exits(self):
        with pytest.raises(SystemExit):
            parse_args(["nonexistent_dataset"])

    def test_list_datasets_exits(self):
        with pytest.raises(SystemExit) as exc_info:
            parse_args(["--list-datasets"])
        assert exc_info.value.code == 0

    def test_info_exits(self):
        with pytest.raises(SystemExit) as exc_info:
            parse_args(["--info", "ecog"])
        assert exc_info.value.code == 0

    def test_info_unknown_exits_nonzero(self):
        with pytest.raises(SystemExit) as exc_info:
            parse_args(["--info", "nonexistent"])
        assert exc_info.value.code == 1

    def test_no_args_exits(self):
        with pytest.raises(SystemExit):
            parse_args([])
