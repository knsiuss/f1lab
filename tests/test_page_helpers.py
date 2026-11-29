# -*- coding: utf-8 -*-
"""The pure helpers written inside the Streamlit pages, called without Streamlit.

The pages under ``src/pages`` cannot be imported: their file names start with a
digit, and importing one runs the whole page body (``st.session_state``, cached
FastF1 loads, live HTTP requests). So the helpers that decide what the reader
actually sees -- ordinals, "not classified", lap-time formatting, the one-line
verdicts -- were never executed by any test, and a ``NameError`` or a bad
``str.format`` inside them would have shipped silently.

This module compiles the named top-level functions (and the module-level lookup
tables they read) straight out of the page source, as
``tests/test_rain_chart.py`` does, and calls them with their dependencies
injected. Nothing here imports a page or touches ``streamlit``.

Every assertion pins a value the page shows. The inputs are deliberately the
awkward ones the live frames contain: ``None``, ``NaN``, empty strings, an
unreadable cell, a negative gap, a driver code with no full name.
"""

import ast
import logging
import sys
import types
from pathlib import Path
from typing import Any

import pandas as pd

from backtest import METRICS as BACKTEST_METRICS
from styles import COMPOUND_COLORS

PAGES = Path(__file__).parent.parent / 'src' / 'pages'

DASH = '\u2014'


def _helpers(page, names, injected=None):
    """Compile the named top-level definitions of one page file.

    A name is either a helper (``_ordinal``) or a module-level lookup table the
    helper reads (``QUALITY_WORDS``); both are pulled out of the same parse, so
    the tables under test are the page's own, not copies. Returns the
    namespace, so ``namespace['_ordinal']`` is a plain callable.
    """
    path = PAGES / page
    tree = ast.parse(path.read_text(encoding='utf-8'))
    wanted = set(names)
    body = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in wanted:
            # A page decorator (@st.cache_data, @st.fragment) only wires the
            # function into Streamlit's rerun machinery; the body is unchanged,
            # and calling through the wrapper would need a script run.
            node.decorator_list = []
            body.append(node)
        elif isinstance(node, ast.Assign) and any(
                isinstance(target, ast.Name) and target.id in wanted
                for target in node.targets):
            body.append(node)
    found = {node.name for node in body if isinstance(node, ast.FunctionDef)}
    found |= {target.id for node in body if isinstance(node, ast.Assign)
              for target in node.targets if isinstance(target, ast.Name)}
    assert not wanted - found, f'{page} no longer defines {sorted(wanted - found)}'

    namespace = {'pd': pd, **(injected or {})}
    exec(compile(ast.Module(body=body, type_ignores=[]), str(path), 'exec'),
         namespace)
    return namespace


# ---------------------------------------------------------------------------
# 4_Report.py -- the wording of a race report
# ---------------------------------------------------------------------------

def _report(*names, **injected):
    return _helpers('4_Report.py', names, injected)


def test_report_ordinals_keep_the_teen_exception():
    ordinal = _report('_ordinal', '_int_or_none')['_ordinal']
    assert ordinal(1) == '1st'
    assert ordinal(2) == '2nd'
    assert ordinal(3) == '3rd'
    assert ordinal(4) == '4th'
    assert ordinal(9) == '9th'
    assert ordinal(10) == '10th'
    assert ordinal(20) == '20th'      # not '20st' or '20nd'
    assert ordinal(11) == '11th'      # not '11st'
    assert ordinal(12) == '12th'
    assert ordinal(13) == '13th'      # not '13rd'
    assert ordinal(21) == '21st'      # the exception is per hundred, not global
    assert ordinal(22) == '22nd'
    assert ordinal(23) == '23rd'
    assert ordinal(111) == '111th'
    assert ordinal(112) == '112th'


def test_report_ordinal_of_an_unreadable_cell_is_an_em_dash():
    ordinal = _report('_ordinal', '_int_or_none')['_ordinal']
    assert ordinal(None) == DASH
    assert ordinal(float('nan')) == DASH
    assert ordinal('abc') == DASH
    assert ordinal('') == DASH
    assert ordinal('7') == '7th'      # a numeric string still reads
    assert ordinal(3.9) == '3rd'      # a float is truncated, not rounded


def test_report_int_or_none_reads_a_frame_cell_or_says_nothing():
    read = _report('_int_or_none')['_int_or_none']
    assert read('5') == 5
    assert read(3.9) == 3
    assert read(True) == 1
    assert read(None) is None
    assert read(float('nan')) is None
    assert read('x') is None
    assert read('') is None
    assert read([1]) is None


def test_report_number_or_none_reads_a_float_cell_or_says_nothing():
    read = _report('_number_or_none')['_number_or_none']
    assert read('2.5') == 2.5
    assert read(3) == 3.0
    assert isinstance(read(3), float)
    assert read(None) is None
    assert read(float('nan')) is None
    assert read('x') is None


def test_report_weather_readings_format_or_fall_back():
    read = _report('_reading')['_reading']
    assert read(1.234, 'C') == '1.2 C'
    assert read(5, 'km/h', 0) == '5 km/h'
    assert read(0.0, 'mm', 2) == '0.00 mm'
    assert read(None) == DASH
    assert read('') == DASH
    assert read('x') == DASH
    assert read(float('nan')) == DASH


def test_report_temperature_span_needs_both_ends():
    span = _report('_span_text')['_span_text']
    assert span(18.8, 23.4) == '18.8\u201323.4 C'
    assert span(None, 23.4) == 'range n/a'
    assert span(18.8, None) == 'range n/a'
    assert span('x', 23.4) == 'range n/a'
    assert span(1, 2) == '1.0\u20132.0 C'


def test_report_wind_converts_metres_per_second_to_kmh():
    wind = _report('_wind_kmh')['_wind_kmh']
    assert wind(10) == '36 km/h'
    assert wind(2.5, 1) == '9.0 km/h'
    assert wind(0) == '0 km/h'
    assert wind(-1) == '-4 km/h'      # no clamping, the feed can say so
    assert wind(None) == DASH
    assert wind('x') == DASH


def test_report_horizon_text_covers_every_band():
    horizon = _report('_horizon_text')['_horizon_text']
    assert horizon(None) == 'an unknown lead time'
    assert horizon(-1) == 'a session that has already started'
    assert horizon(0) == 'under an hour ahead'
    assert horizon(0.5) == 'under an hour ahead'
    assert horizon(1) == 'about 1 hours ahead'
    assert horizon(47.9) == 'about 48 hours ahead'
    assert horizon(48) == 'about 2 days ahead'   # the switch happens at 48
    assert horizon(120) == 'about 5 days ahead'


def _stints(rows):
    return pd.DataFrame(rows)


def test_report_stint_rows_number_the_runs_in_lap_order():
    rows = _report('_stint_rows')['_stint_rows']
    frame = _stints([
        {'Driver': 'VER', 'Stint': 2, 'Compound': 'HARD', 'Laps': 20},
        {'Driver': 'VER', 'Stint': 1, 'Compound': 'SOFT', 'Laps': 14},
        {'Driver': 'HAM', 'Stint': 1, 'Compound': 'MEDIUM', 'Laps': 30},
    ])
    out = rows(frame, {'VER': 'Max Verstappen'})
    assert len(out) == 3
    # Grouped by driver (alphabetical), and each driver's runs re-ordered by
    # stint number even though the frame arrived with HARD first.
    assert out[0] == {'driver': 'HAM', 'run': 'Run 1', 'compound': 'MEDIUM',
                      'laps': '30'}
    assert out[1] == {'driver': 'Max Verstappen', 'run': 'Run 1',
                      'compound': 'SOFT', 'laps': '14'}
    assert out[2] == {'driver': 'Max Verstappen', 'run': 'Run 2',
                      'compound': 'HARD', 'laps': '20'}


def test_report_stint_rows_survive_a_bare_frame():
    rows = _report('_stint_rows')['_stint_rows']
    assert rows(None, {}) == []
    assert rows(pd.DataFrame(), {}) == []
    # No Stint column: the frame order is the run order.
    no_stint = _stints([{'Driver': 'VER', 'Compound': 'SOFT', 'Laps': 5},
                        {'Driver': 'VER', 'Compound': 'HARD', 'Laps': 7}])
    out = rows(no_stint, {})
    assert [row['run'] for row in out] == ['Run 1', 'Run 2']
    assert [row['compound'] for row in out] == ['SOFT', 'HARD']
    # A driver code with no full name stays a code; missing cells become ''.
    bare = _stints([{'Driver': 'VER', 'Stint': 1}])
    assert rows(bare, {}) == [{'driver': 'VER', 'run': 'Run 1',
                               'compound': '', 'laps': ''}]


class _FakeSession:
    """The two attributes `_session_extras` reads off a FastF1 session."""

    def __init__(self, laps, drivers=None):
        self.laps = laps
        if drivers is not None:
            self.drivers = drivers


LOGGER_NAME = 'page-helpers-4-report'


def _extras(monkeypatch, *, session=None, load_error=None, pits=None,
            pits_error=None, stints=None, stints_error=None):
    """`_session_extras` with a fake session, fake feeds, and a real logger."""
    stub = types.ModuleType('fastf1_extended')

    def read_pits(_session):
        if pits_error is not None:
            raise pits_error
        return pits

    def read_stints(_session):
        if stints_error is not None:
            raise stints_error
        return stints

    stub.get_pit_stops = read_pits
    stub.get_tyre_stints = read_stints
    monkeypatch.setitem(sys.modules, 'fastf1_extended', stub)

    def load_session(_year, _race, _session_type, weather=True, messages=True):
        assert weather is False and messages is False, \
            'the page must not fetch feeds it does not read'
        if load_error is not None:
            raise load_error
        return session

    namespace = _report('_stint_rows', '_session_extras',
                        logger=logging.getLogger(LOGGER_NAME))
    namespace['load_fastf1_session'] = load_session
    return namespace['_session_extras']


def _records(caplog):
    return [record for record in caplog.records if record.name == LOGGER_NAME]


def test_report_extras_of_a_missing_session_change_nothing(monkeypatch, caplog):
    caplog.set_level(logging.DEBUG, logger=LOGGER_NAME)
    extras, sections, stints, names = _extras(monkeypatch, session=None)(
        2026, 'Monza')
    assert extras == {}
    assert sections == []
    assert stints is None
    assert names == {}
    assert _records(caplog) == []


def test_report_extras_collect_pits_laps_and_the_tyre_section(monkeypatch,
                                                             caplog):
    caplog.set_level(logging.DEBUG, logger=LOGGER_NAME)
    laps = pd.DataFrame([{'Driver': 'VER', 'LapNumber': 1}])
    pits = pd.DataFrame([{'Driver': 'VER'}, {'Driver': 'HAM'},
                         {'Driver': 'VER'}])
    stints = _stints([
        {'Driver': 'VER', 'Stint': 1, 'Compound': 'SOFT', 'Laps': 14},
        {'Driver': 'HAM', 'Stint': 1, 'Compound': 'MEDIUM', 'Laps': 30},
    ])
    session = _FakeSession(laps, drivers={'VER': 'Max Verstappen',
                                          'HAM': 'Lewis Hamilton'})
    extras, sections, returned_stints, names = _extras(
        monkeypatch, session=session, pits=pits, stints=stints)(2026, 'Monza')

    assert extras['pit_stops'] == 3
    assert extras['pits'] is pits
    assert extras['laps'] is laps
    assert names == {'VER': 'Max Verstappen', 'HAM': 'Lewis Hamilton'}
    assert returned_stints is stints
    assert len(sections) == 1
    assert sections[0].startswith('### Tyre strategy')
    # The section names drivers the way the page does, not by code.
    assert 'Max Verstappen | Run 1 | SOFT | 14' in sections[0]
    assert 'Lewis Hamilton | Run 1 | MEDIUM | 30' in sections[0]
    assert _records(caplog) == []


def test_report_extras_log_a_failed_pit_feed_and_keep_going(monkeypatch,
                                                             caplog):
    caplog.set_level(logging.DEBUG, logger=LOGGER_NAME)
    laps = pd.DataFrame([{'Driver': 'VER', 'LapNumber': 1}])
    stints = _stints([{'Driver': 'VER', 'Stint': 1, 'Compound': 'SOFT',
                       'Laps': 14}])
    extras, sections, _, _ = _extras(
        monkeypatch, session=_FakeSession(laps),
        pits_error=TypeError('no pit column'),
        stints=stints)(2026, 'Monza')

    records = _records(caplog)
    assert len(records) == 1
    assert records[0].levelno == logging.INFO
    assert 'Pit stop feed unavailable for Monza' in records[0].getMessage()
    assert 'no pit column' in records[0].getMessage()
    assert 'pit_stops' not in extras        # nothing invented
    assert extras['laps'] is laps           # the later feed still ran
    assert sections[0].startswith('### Tyre strategy')


def test_report_extras_log_a_dropped_tyre_section(monkeypatch, caplog):
    caplog.set_level(logging.DEBUG, logger=LOGGER_NAME)
    laps = pd.DataFrame([{'Driver': 'VER', 'LapNumber': 1}])
    pits = pd.DataFrame([{'Driver': 'VER'}])
    extras, sections, stints, _ = _extras(
        monkeypatch, session=_FakeSession(laps), pits=pits,
        stints_error=RuntimeError('stint frame exploded'))(2026, 'Monza')

    records = _records(caplog)
    assert len(records) == 1
    assert records[0].levelno == logging.WARNING   # a warning, not a debug line
    assert 'Tyre strategy section dropped for Monza' in records[0].getMessage()
    assert 'stint frame exploded' in records[0].getMessage()
    assert sections == []
    assert stints is None
    assert extras['pit_stops'] == 1                # the pit feed still counted


def test_report_extras_log_a_session_that_will_not_load(monkeypatch, caplog):
    caplog.set_level(logging.DEBUG, logger=LOGGER_NAME)
    extras, sections, stints, names = _extras(
        monkeypatch, load_error=RuntimeError('archive offline'))(2026, 'Monza')

    records = _records(caplog)
    assert len(records) == 1
    assert records[0].levelno == logging.WARNING
    assert 'Session extras unavailable for Monza' in records[0].getMessage()
    assert 'archive offline' in records[0].getMessage()
    assert (extras, sections, stints, names) == ({}, [], None, {})


def test_report_extras_keep_a_code_when_the_driver_table_is_missing(monkeypatch,
                                                                   caplog):
    caplog.set_level(logging.DEBUG, logger=LOGGER_NAME)
    stints = _stints([{'Driver': 'VER', 'Stint': 1, 'Compound': 'SOFT',
                       'Laps': 14}])
    # `_FakeSession(laps)` without `drivers`: getattr falls back to {}.
    _, sections, _, names = _extras(
        monkeypatch, session=_FakeSession(pd.DataFrame()),
        stints=stints)(2026, 'Monza')
    assert names == {}
    assert 'VER | Run 1 | SOFT | 14' in sections[0]


# ---------------------------------------------------------------------------
# 5_Replay.py -- what the player and the comparison print
# ---------------------------------------------------------------------------

def _replay(*names):
    return _helpers('5_Replay.py', names, {'Any': Any})


def test_replay_lap_time_is_minutes_and_thousandths():
    lap = _replay('_format_lap_time')['_format_lap_time']
    assert lap(90.5) == '1:30.500'
    assert lap(59.0) == '0:59.000'
    assert lap(0) == '0:00.000'
    assert lap(125.1234) == '2:05.123'
    assert lap('83.5') == '1:23.500'


def test_replay_lap_time_of_an_unreadable_value_is_a_placeholder():
    lap = _replay('_format_lap_time')['_format_lap_time']
    assert lap(None) == '--.---'
    assert lap('') == '--.---'
    assert lap('abc') == '--.---'


def test_replay_duration_switches_to_hours_only_when_there_are_some():
    duration = _replay('_format_duration')['_format_duration']
    assert duration(90.5) == '1:30'
    assert duration(59.6) == '1:00'          # rounded up into the next minute
    assert duration(3600) == '1:00:00'
    assert duration(3661) == '1:01:01'
    assert duration(-5) == '0:00'            # negative clamps to zero
    assert duration(None) == '--:--'
    assert duration('x') == '--:--'


def test_replay_driver_label_carries_the_team_when_there_is_one():
    label = _replay('_driver_label')['_driver_label']
    assert label({'acronym': 'VER', 'team': 'Red Bull'}) == 'VER - Red Bull'
    assert label({'acronym': 'VER'}) == 'VER'
    assert label({'team': 'Ferrari'}) == 'Ferrari'
    assert label({'acronym': '  ', 'team': ' '}) == 'unknown driver'
    assert label({}) == 'unknown driver'


def test_replay_surname_is_the_last_word_and_is_not_shouted():
    surname = _replay('_surname')['_surname']
    assert surname('Lando NORRIS') == 'Norris'
    assert surname('Max Verstappen') == 'Verstappen'   # mixed case is kept
    assert surname('NORRIS') == 'Norris'
    assert surname('') == 'That driver'
    assert surname('   ') == 'That driver'
    assert surname(None) == 'That driver'


def test_replay_display_name_sentence_cases_the_shouted_parts():
    display = _replay('_display_name')['_display_name']
    assert display('Max VERSTAPPEN') == 'Max Verstappen'
    assert display('Lando NORRIS') == 'Lando Norris'
    assert display('Van DOORN') == 'Van Doorn'
    assert display('x') == 'x'                         # one letter is left alone
    assert display('') == 'That driver'
    assert display(None) == 'That driver'


def test_replay_phase_label_splits_the_lap_into_thirds():
    phase = _replay('_phase_label')['_phase_label']
    assert phase(1, 3) == 'the first third of the lap'
    assert phase(2, 3) == 'the middle of the lap'
    assert phase(3, 3) == 'the last third of the lap'
    assert phase(0.5, 10) == 'the first third of the lap'
    assert phase(5, 3) == 'the last third of the lap'
    assert phase(1, None) == 'one part of the lap'
    assert phase('x', 3) == 'one part of the lap'


# ---------------------------------------------------------------------------
# 6_Analysis.py -- the table cells and the verdict sentences
# ---------------------------------------------------------------------------

def _analysis(*names):
    return _helpers('6_Analysis.py', names)


def test_analysis_num_formats_a_cell_and_refuses_to_guess():
    num = _analysis('_num')['_num']
    assert num(3.14159) == '3.14'
    assert num(3.14159, 3) == '3.142'
    assert num('2.5') == '2.50'
    assert num(1.5, 1, 's') == '1.5s'
    assert num(1.0, 0, '%') == '1%'
    assert num(0) == '0.00'
    assert num(-1.5) == '-1.50'
    assert num(None) == '-'
    assert num(float('nan')) == '-'
    assert num('x') == '-'


def test_analysis_quality_cell_reads_the_level_or_passes_it_through():
    cell = _analysis('_quality_cell', 'QUALITY_WORDS', 'QUALITY_TONES')['_quality_cell']
    assert cell('good') == {'value': 'Good', 'tone': 'good'}
    assert cell('MODERATE') == {'value': 'Medium', 'tone': 'accent'}
    assert cell('insufficient') == {'value': 'Not enough data', 'tone': 'dim'}
    assert cell('weird') == {'value': 'weird', 'tone': 'dim'}
    assert cell(None) == {'value': 'n/a', 'tone': 'dim'}
    assert cell('') == {'value': 'n/a', 'tone': 'dim'}


def test_analysis_confidence_cell_keeps_the_word_it_was_given():
    cell = _analysis('_confidence_cell', 'CONFIDENCE_TONES')['_confidence_cell']
    assert cell('high') == {'value': 'high', 'tone': 'good'}
    assert cell('medium') == {'value': 'medium', 'tone': 'accent'}
    assert cell('low') == {'value': 'low', 'tone': 'dim'}
    assert cell('HIGH') == {'value': 'HIGH', 'tone': 'good'}
    assert cell(None) == {'value': 'n/a', 'tone': 'dim'}


def test_analysis_flag_cell_colours_the_flag_it_recognises():
    cell = _analysis('_flag_cell')['_flag_cell']
    assert cell('RED') == {'value': 'RED', 'tone': 'bad'}
    assert cell('red flag') == {'value': 'red flag', 'tone': 'bad'}
    assert cell('Yellow Flag') == {'value': 'Yellow Flag', 'tone': 'accent'}
    assert cell('GREEN') == {'value': 'GREEN', 'tone': 'good'}
    assert cell('BLUE') == {'value': 'BLUE', 'tone': 'accent'}
    assert cell('SAFETY CAR') == {'value': 'SAFETY CAR', 'tone': 'dim'}
    assert cell('') == {'value': '-', 'tone': 'dim'}
    assert cell(None) == {'value': '-', 'tone': 'dim'}


def test_analysis_weakest_level_picks_the_least_trustworthy_one():
    weakest = _analysis('_weakest_level')['_weakest_level']
    assert weakest([]) == 'insufficient'          # nothing to go on
    assert weakest([None, '']) == 'insufficient'
    assert weakest(['good']) == 'good'
    assert weakest(['good', 'low']) == 'low'
    assert weakest(['low', 'moderate']) == 'low'
    assert weakest(['moderate', 'good']) == 'moderate'
    assert weakest(['low', None]) == 'low'
    # An unrecognised level is treated as the least trustworthy of all, not as
    # a zero that a known level then beats.
    assert weakest(['good', 'weird']) == 'weird'
    assert weakest(['weird', 'good']) == 'weird'


def test_analysis_pace_verdict_names_the_quicker_driver():
    verdict = _analysis('_pace_verdict')['_pace_verdict']
    quicker = verdict({'diff': -0.234, 'n_a': 12, 'n_b': 10,
                       'confidence': 'low'}, 'VER', 'HAM')
    assert 'VER was 0.234s per lap quicker than HAM' in quicker
    assert 'from 12 and 10 clean laps' in quicker
    assert '(low confidence)' in quicker

    slower = verdict({'diff': 0.5, 'n_a': 12, 'n_b': 10,
                      'confidence': 'good'}, 'VER', 'HAM')
    assert 'HAM was 0.500s per lap quicker than VER' in slower


def test_analysis_pace_verdict_admits_it_has_no_numbers():
    verdict = _analysis('_pace_verdict')['_pace_verdict']
    empty = 'There is not enough data to compare these two drivers.'
    assert verdict({'diff': None}, 'VER', 'HAM') == empty
    assert verdict({'diff': 'x'}, 'VER', 'HAM') == empty
    assert verdict({}, 'VER', 'HAM') == empty
    assert verdict({'diff': float('nan')}, 'VER', 'HAM') == empty


def test_analysis_session_verdict_signs_the_delta():
    verdict = _analysis('_session_verdict')['_session_verdict']
    quicker = verdict(pd.DataFrame([{'Driver': 'VER', 'Delta': -0.15}]),
                      'Qualifying', 'Race')
    assert quicker.startswith('VER was 0.150s per lap quicker in the Qualifying '
                              'than in the Race')
    assert 'wear of the tyre taken out' in quicker

    slower = verdict(pd.DataFrame([{'Driver': 'VER', 'Delta': 0.15}]),
                     'Qualifying', 'Race')
    assert slower.startswith('VER was 0.150s per lap slower in the Qualifying')

    empty = 'There is not enough data to compare the two sessions.'
    assert verdict(pd.DataFrame(), 'Qualifying', 'Race') == empty
    assert verdict(pd.DataFrame([{'Driver': 'VER', 'Delta': 'x'}]),
                   'Qualifying', 'Race') == empty


def test_analysis_clock_prints_a_live_feed_time_or_a_dash():
    clock = _analysis('_clock')['_clock']
    assert clock(pd.Timestamp('2026-03-08 14:05:09')) == '14:05:09 UTC'
    assert clock(pd.Timestamp('2026-03-08 14:05:09.123456')) == '14:05:09 UTC'
    assert clock(None) == '-'
    assert clock(pd.NaT) == '-'
    assert clock('14:00') == '-'          # a bare string is not a timestamp


def test_analysis_shift_verdict_names_the_biggest_mover():
    verdict = _analysis('_shift_verdict')['_shift_verdict']
    text = verdict(pd.DataFrame([{'Driver': 'NOR', 'AbsShift': 1.234}]))
    assert 'NOR shows the largest change' in text
    assert 'a total shift of 1.23' in text
    assert verdict(pd.DataFrame()) == \
        'There is not enough data to compare the two races.'


# ---------------------------------------------------------------------------
# 2_HeadToHead.py -- the duel table and its verdict
# ---------------------------------------------------------------------------

def _h2h(*names):
    return _helpers('2_HeadToHead.py', names)


def test_h2h_score_parses_only_a_clean_pair():
    parse = _h2h('_parse_h2h')['_parse_h2h']
    assert parse('9 - 10') == (9, 10)
    assert parse('5-3') == (5, 3)
    assert parse(' 4 - 4 ') == (4, 4)
    assert parse('abc') == (0, 0)
    assert parse('1-2-3') == (0, 0)
    assert parse('') == (0, 0)
    assert parse(None) == (0, 0)
    assert parse(7) == (0, 0)


def test_h2h_norm_high_clamps_between_zero_and_one():
    norm = _h2h('_norm_high')['_norm_high']
    assert norm(5, 10) == 0.5
    assert norm(10, 10) == 1.0
    assert norm(20, 10) == 1.0        # a value above the best is clamped
    assert norm(-5, 10) == 0.0        # a negative share is clamped
    assert norm(5, 0) == 0.0          # no best to divide by


def test_h2h_norm_low_inverts_and_handles_a_tie():
    norm = _h2h('_norm_low')['_norm_low']
    assert norm(1, 1, 10) == 1.0      # the best finishes
    assert norm(10, 1, 10) == 0.0     # the worst finishes
    assert abs(norm(3, 1, 10) - 7 / 9) < 1e-12
    assert norm(5, 5, 5) == 1.0       # everyone equal: nobody is behind
    assert norm(0, 1, 10) == 1.0      # clamped
    assert norm(float('nan'), 1, 10) == 0.0


def test_h2h_leaders_know_which_way_the_metric_runs():
    high = _h2h('_leader_high')['_leader_high']
    low = _h2h('_leader_low')['_leader_low']
    assert high(3, 2) == 'left'
    assert high(2, 3) == 'right'
    assert high(2, 2) == ''
    assert low(3, 2) == 'right'       # fewer is better
    assert low(2, 3) == 'left'
    assert low(2, 2) == ''


def test_h2h_best_finish_ignores_what_is_not_a_position():
    best = _h2h('_best_finish')['_best_finish']
    assert best([3, 1, 5]) == 1
    assert best(['x', 4]) == 4
    assert best([12.7]) == 12
    assert best([float('nan')]) is None
    assert best([]) is None


def test_h2h_finish_cell_highlights_the_better_finish():
    cell = _h2h('_finish_cell')['_finish_cell']
    assert cell(float('nan'), 3) == {'value': 'not classified', 'tone': 'dim'}
    assert cell(2, 5) == {'value': 'P2', 'tone': 'strong'}
    assert cell(5, 2) == {'value': 'P5', 'tone': ''}
    assert cell(2, 2) == {'value': 'P2', 'tone': ''}      # a tie highlights nobody
    assert cell(2, float('nan')) == {'value': 'P2', 'tone': 'strong'}


def test_h2h_gap_text_says_winner_status_or_seconds():
    gap = _h2h('_gap_text', '_STATUS_WORDS')['_gap_text']
    assert gap(0.0, 1, 'Finished') == 'Winner'
    assert gap(None, 1, 'DNF') == 'Winner'            # the position wins first
    assert gap(3.5, 2, 'Finished') == '+3.500s'
    assert gap(None, 4, 'DNF') == 'did not finish'
    assert gap(None, 4, 'DSQ') == 'disqualified'
    assert gap(None, 4, 'Lapped') == 'Lapped'         # anything else is title-cased
    assert gap(None, 4, 'Finished') == 'n/a'
    assert gap('junk', 2, '') == 'junk'


def test_h2h_verdict_text_leads_with_the_points():
    verdict = _h2h('_verdict_text')['_verdict_text']
    text = verdict('VER', 'HAM', 10, 6, 4, 200, 150, 2.1, 3.4)
    assert 'VER is ahead of HAM' in text
    assert '200 points to 150' in text
    assert 'in 6 of the 10 races against 4' in text


def test_h2h_verdict_text_falls_back_to_wins_then_average_finish():
    verdict = _h2h('_verdict_text')['_verdict_text']
    level_points = verdict('VER', 'HAM', 10, 4, 6, 150, 150, 2.1, 3.4)
    assert 'the points are level (150 each)' in level_points
    assert 'HAM finished ahead more often (6 races to 4)' in level_points

    level_all = verdict('VER', 'HAM', 10, 5, 5, 150, 150, 2.1, 3.4)
    assert 'each finished ahead in 5 of the 10 races' in level_all
    assert 'VER at P2.1 against P3.4' in level_all

    no_average = verdict('VER', 'HAM', 10, 5, 5, 150, 150,
                         float('nan'), float('nan'))
    assert 'estimated average finish' not in no_average


# ---------------------------------------------------------------------------
# 3_Predictor.py -- the accuracy tab in plain words
# ---------------------------------------------------------------------------

def _predictor(*names):
    return _helpers('3_Predictor.py', names,
                    {'BACKTEST_METRICS': BACKTEST_METRICS})


def test_predictor_ordinal_matches_the_report_page_rule():
    ordinal = _predictor('_ordinal')['_ordinal']
    assert ordinal(1) == '1st'
    assert ordinal(3) == '3rd'
    assert ordinal(4) == '4th'
    assert ordinal(10) == '10th'
    assert ordinal(20) == '20th'
    assert ordinal(11) == '11th'
    assert ordinal(13) == '13th'
    assert ordinal(21) == '21st'
    assert ordinal(22) == '22nd'
    assert ordinal(111) == '111th'
    assert ordinal('7') == '7th'


def test_predictor_initials_take_the_first_and_last_word():
    initials = _predictor('_initials')['_initials']
    assert initials('Max Verstappen') == 'MV'
    assert initials('Jean-Eric Vergne') == 'JV'
    assert initials('Van DOORN') == 'VD'
    assert initials('Verstappen') == 'VE'
    assert initials('') == '?'
    assert initials('   ') == '?'
    assert initials(None) == '?'


def test_predictor_metric_value_speaks_percent_or_places():
    value = _predictor('_metric_value')['_metric_value']
    assert value('exact_match_rate', 0.1234) == '12%'
    assert value('podium_overlap', 1.0) == '100%'
    assert value('mae', 1.234) == '1.23'
    assert value('spearman', -0.5) == '-0.50'
    assert value('mae', None) == 'not enough races'
    assert value('mae', float('nan')) == 'not enough races'
    assert value('mae', 'abc') == 'abc'


def test_predictor_better_side_respects_the_metric_direction():
    better = _predictor('_better_side')['_better_side']
    assert better('mae', 1.0, 2.0) == 'model'          # lower is better
    assert better('mae', 2.0, 1.0) == 'baseline'
    assert better('points_mae', 0.5, 0.4) == 'baseline'
    assert better('spearman', 0.5, 0.4) == 'model'     # higher is better
    assert better('spearman', 0.4, 0.5) == 'baseline'
    assert better('mae', 1.0, 1.0) is None             # a tie has no side
    assert better('mae', None, 2.0) is None
    assert better('mae', 'x', 2.0) is None
    assert better('mae', float('nan'), 2.0) is None


def test_predictor_risk_labels_follow_the_gap_to_the_neighbours():
    risk = _predictor('_risk_labels', 'RISK_GAPS')['_risk_labels']
    assert risk(pd.DataFrame({'Score': [0.5, 0.49, 0.40, 0.2]})) == \
        ['High', 'High', 'Low', 'Low']
    assert risk(pd.DataFrame({'Score': [0.5, 0.48, 0.47]})) == \
        ['Medium', 'High', 'High']
    assert risk(pd.DataFrame({'Score': [0.5, 0.3]})) == ['Low', 'Low']
    assert risk(pd.DataFrame({'Score': [0.5]})) == ['Low']   # no neighbour at all


def test_predictor_comparison_confidence_steps_with_the_race_count():
    confidence = _predictor('_comparison_confidence')['_comparison_confidence']
    assert confidence({'n_races': 20}) == 'good'
    assert confidence({'n_races': 19}) == 'moderate'
    assert confidence({'n_races': 10}) == 'moderate'
    assert confidence({'n_races': 9}) == 'low'
    assert confidence({'n_races': 2}) == 'low'
    assert confidence({'n_races': 1}) == 'insufficient'
    assert confidence({}) == 'insufficient'
    assert confidence({'n_races': None}) == 'insufficient'


def test_predictor_closer_label_names_the_winner_of_the_run():
    closer = _predictor('_closer_label')['_closer_label']
    assert closer({'mae_model': 1.0, 'mae_baseline': 2.0}) == 'The model'
    assert closer({'mae_model': 2.0, 'mae_baseline': 1.0}) == 'The starting order'
    assert closer({'mae_model': 1.0, 'mae_baseline': 1.0}) == 'A tie'
    assert closer({'mae_model': float('nan'), 'mae_baseline': 1.0}) == DASH
    assert closer({'mae_model': 'x', 'mae_baseline': 1.0}) == DASH
    assert closer({}) == DASH


def test_predictor_plain_verdict_takes_the_sport_vocabulary_out():
    verdict = _predictor('_plain_verdict', '_VERDICT_PLAIN')['_plain_verdict']
    assert verdict('the model does NOT beat the grid baseline') == \
        'the model does not beat simply copying the starting order'
    assert verdict('position MAE') == 'average error in positions'
    assert verdict('nothing to swap') == 'nothing to swap'
    assert verdict(None) == ''
    assert verdict('') == ''


def test_predictor_caveat_states_the_measured_numbers():
    caveat = _predictor('_plain_caveat', '_MODEL_PLAIN')['_plain_caveat']
    without_run = caveat()
    assert 'accuracy tab' in without_run
    assert caveat({'n_races': 0}) == without_run

    beaten = caveat({'n_races': 5, 'mae_model': 2.0, 'mae_baseline': 3.0,
                     'mae_model_beats_baseline': 4})
    assert '2.00 places away from the real finishing order' in beaten
    assert 'against 3.00 for simply copying the starting order' in beaten
    assert 'closer than simply copying the starting order in 4 of 5 races' in beaten
    assert 'It does beat simply copying the starting order on average' in beaten

    lost = caveat({'n_races': 5, 'mae_model': 3.0, 'mae_baseline': 2.0,
                   'mae_model_beats_baseline': 1})
    assert 'It did not beat simply copying the starting order' in lost

    level = caveat({'n_races': 5, 'mae_model': 2.0, 'mae_baseline': 2.0,
                    'mae_model_beats_baseline': 2})
    assert 'It only matches simply copying the starting order' in level

    unknown = caveat({'n_races': 5, 'mae_model': None, 'mae_baseline': 2.0})
    assert 'it was not possible to compare it with the starting order' in unknown


# ---------------------------------------------------------------------------
# 7_Competitor.py -- the rival page's cells and verdicts
# ---------------------------------------------------------------------------

def _competitor(*names):
    return _helpers('7_Competitor.py', names)


def test_competitor_as_int_refuses_nan_and_text():
    read = _competitor('_as_int')['_as_int']
    assert read('5') == 5
    assert read(' 7 ') == 7
    assert read(4.7) == 4
    assert read(True) == 1
    assert read(None) is None
    assert read(float('nan')) is None
    assert read(float('inf')) is None
    assert read('x') is None
    assert read([1]) is None


def test_competitor_as_float_refuses_nan_and_text():
    read = _competitor('_as_float')['_as_float']
    assert read('2.5') == 2.5
    assert read(3) == 3.0
    assert read(None) is None
    assert read(float('nan')) is None
    assert read('x') is None


def test_competitor_quality_cell_says_unknown_for_anything_it_cannot_read():
    cell = _competitor('_quality_cell', '_QUALITY_WORDS',
                       '_QUALITY_TONES')['_quality_cell']
    assert cell('good') == {'value': 'Good', 'tone': 'good'}
    assert cell('MODERATE') == {'value': 'Medium', 'tone': 'accent'}
    assert cell('low') == {'value': 'Low', 'tone': 'dim'}
    assert cell(None) == {'value': 'Unknown', 'tone': 'dim'}
    assert cell('weird') == {'value': 'Unknown', 'tone': 'dim'}


def test_competitor_position_word_says_question_mark_for_a_blank():
    word = _competitor('_position_word')['_position_word']
    assert word(1) == '1st'
    assert word(3) == '3rd'
    assert word(4) == '4th'
    assert word(11) == '11th'
    assert word(13) == '13th'
    assert word(22) == '22nd'
    assert word('3') == '3rd'
    assert word(None) == '?'
    assert word('x') == '?'


def test_competitor_distinct_counts_or_gives_up():
    distinct = _competitor('_distinct')['_distinct']
    assert distinct(pd.DataFrame({'a': [1, 1, 2]}), 'a') == 2
    assert distinct(pd.DataFrame({'a': [1]}), 'missing') == 0
    assert distinct(None, 'a') == 0


def _watch(rows):
    return pd.DataFrame(rows)


def test_competitor_watchlist_verdict_names_the_closest_rival():
    verdict = _competitor('_watchlist_verdict', '_as_int', '_as_float',
                          '_position_word', '_QUALITY_WORDS',
                          '_QUALITY_TONES')['_watchlist_verdict']
    watch = _watch([
        {'Driver': 'VER', 'Rank': 1, 'Points': 200, 'GapToFocus': 0.0},
        {'Driver': 'NOR', 'Rank': 2, 'Points': 180, 'GapToFocus': -20.0},
    ])
    text = verdict(watch, 'VER')
    assert 'VER is 1st in the championship on 200 points' in text
    assert 'the closest rival on points is NOR (-20 points)' in text

    behind = _watch([
        {'Driver': 'VER', 'Rank': 4, 'Points': 100, 'GapToFocus': 0.0},
        {'Driver': 'NOR', 'Rank': 5, 'Points': 85, 'GapToFocus': 15.0},
    ])
    assert 'VER is 4th in the championship' in verdict(behind, 'VER')
    assert 'NOR (+15 points)' in verdict(behind, 'VER')

    level = _watch([
        {'Driver': 'VER', 'Rank': 1, 'Points': 200, 'GapToFocus': 0.0},
        {'Driver': 'NOR', 'Rank': 2, 'Points': 200, 'GapToFocus': 0.0},
    ])
    assert 'NOR (level on points)' in verdict(level, 'VER')

    unknown = _watch([
        {'Driver': 'VER', 'Rank': 1, 'Points': 200, 'GapToFocus': 0.0},
        {'Driver': 'NOR', 'Rank': 2, 'Points': 180, 'GapToFocus': float('nan')},
    ])
    assert 'NOR (gap in points unavailable)' in verdict(unknown, 'VER')

    alone = verdict(watch[watch['Driver'] == 'VER'], 'VER')
    assert 'no other driver is close enough on points' in alone

    assert verdict(watch, 'HAM') == ''      # the focus driver is not listed
    assert verdict(pd.DataFrame(), 'VER') == ''
    assert verdict(None, 'VER') == ''


def test_competitor_watchlist_verdict_says_no_points_when_points_are_missing():
    verdict = _competitor('_watchlist_verdict', '_as_int', '_as_float',
                          '_position_word')['_watchlist_verdict']
    watch = _watch([
        {'Driver': 'VER', 'Rank': 1, 'Points': float('nan'), 'GapToFocus': 0.0},
        {'Driver': 'NOR', 'Rank': 2, 'Points': 100, 'GapToFocus': 0.0},
    ])
    assert 'VER is 1st in the championship on no points' in verdict(watch, 'VER')


def test_competitor_head_to_head_verdict_counts_the_shared_races():
    verdict = _competitor('_head_to_head_verdict', '_as_int')['_head_to_head_verdict']
    text = verdict({'races': 10, 'level': 'good', 'a_wins': 6, 'b_wins': 4,
                    'draws': 0, 'points_diff': 20}, 'VER', 'HAM')
    assert 'In the 10 race(s) where both finished, VER came ahead more often ' \
           '(6 to 4)' in text
    assert 'VER is 20 point(s) ahead HAM' in text

    tied = verdict({'races': 10, 'level': 'good', 'a_wins': 6, 'b_wins': 4,
                    'draws': 2, 'points_diff': -20}, 'VER', 'HAM')
    assert '2 tie(s)' in tied
    assert 'VER is 20 point(s) behind HAM' in tied

    square = verdict({'races': 10, 'level': 'good', 'a_wins': 5, 'b_wins': 5,
                      'draws': 0, 'points_diff': None}, 'VER', 'HAM')
    assert 'they finished level every time (5 to 5)' in square
    assert 'championship points' not in square    # no difference to report

    thin = verdict({'races': 2, 'level': 'insufficient'}, 'VER', 'HAM')
    assert 'have only 2 race(s) in common this season' in thin


def test_competitor_circuit_verdict_waits_for_two_races():
    verdict = _competitor('_circuit_verdict', '_as_int',
                          '_as_float')['_circuit_verdict']
    text = verdict({'races': 5, 'level': 'good', 'winner': 'VER',
                    'avg_places_gained': 2.3}, 'Monza')
    assert '5 race(s) have been run at Monza' in text
    assert 'VER won the most recent one' in text
    assert 'the field finished 2.3 place(s) further forward than where it started' in text

    back = verdict({'races': 5, 'level': 'good', 'winner': 'VER',
                    'avg_places_gained': -1.5}, 'Monza')
    assert 'further back than where it started' in back

    bare = verdict({'races': 5, 'level': 'good'}, 'Monza')
    assert bare == '5 race(s) have been run at Monza.'

    thin = verdict({'races': 1, 'level': 'good', 'winner': 'VER'}, 'Monza')
    assert 'Only 1 race(s) have been run at Monza' in thin
    assert 'not enough data' in thin
    assert verdict({}, 'Monza').startswith('Only 0 race(s)')
    assert 'not enough data' in verdict(
        {'races': 3, 'level': 'insufficient'}, 'Monza')


# ---------------------------------------------------------------------------
# 8_TyreStrategy.py -- the compound colour
# ---------------------------------------------------------------------------

def test_tyre_strategy_compound_colour_matches_the_shared_palette():
    colour = _helpers('8_TyreStrategy.py', ['_compound_colour'],
                      {'COMPOUND_COLORS': COMPOUND_COLORS})['_compound_colour']
    assert COMPOUND_COLORS['SOFT'] == '#FF3333'
    assert colour('SOFT') == '#FF3333'
    assert colour('soft') == '#FF3333'            # the case does not matter
    assert colour('Medium') == COMPOUND_COLORS['MEDIUM']
    assert colour('intermediate') == COMPOUND_COLORS['INTERMEDIATE']
    assert colour('unknown') == '#888888'         # the neutral grey
    assert colour(None) == '#888888'
    assert colour('') == '#888888'
