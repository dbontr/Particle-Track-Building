from trackml_reco import __name__ as pkg_name
from trackml_reco.app.cli import build_parser


def test_package_importable() -> None:
    assert pkg_name == "trackml_reco"


def test_cli_parser_accepts_brancher_choice() -> None:
    parser = build_parser()
    args = parser.parse_args(["--brancher", "ekf"])
    assert args.brancher == "ekf"
