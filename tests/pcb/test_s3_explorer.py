"""Check S3 reset flow and KiCad navigation."""

import json

from pcb import build
from pcb.tools.board_routes import board_routes, trace_connections
from pcb.tools.route_flow import route_flows


def test_reset_pulse_passes_through_tp1(load_board):
    board = load_board("PCW-MC-S3")
    probe = board.by_ref["TP1"].xy
    routes, _ = board_routes(board)
    flows = route_flows(board, routes, trace_connections(board, routes))
    edges = []
    for i, route in enumerate(routes):
        if route.net == "ESP_EN" and probe in route.tips:
            edges.append(route.tips[::-1] if flows[i].reverse else route.tips)
    (sw, entry), (exit_point, junction) = sorted(edges)
    assert entry == exit_point == probe
    assert sw[0] < probe[0] < junction[0]


def test_kicad_viewports_and_net_colours(load_board):
    board = load_board("PCW-MC-S3")
    # GND would light up the entire board. Keep it individually selectable.
    routed = {track.net for track in board.tracks} - {"GND"}
    project = build.ROOT / board.name / "kicad" / f"{board.name}.kicad_pro"
    settings = json.loads(project.read_bytes())
    assert set(settings["net_settings"]["net_colors"]) == routed
    views = settings["board"]["viewports"]
    assert len(views) == 11
    assert all(v["name"].startswith(f"{i:02d} ") for i, v in enumerate(views))
