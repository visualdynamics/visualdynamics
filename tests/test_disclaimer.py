"""The alpha notice, acknowledged before the window takes input.

Brandon, 2026-09-11: an alpha release should make the user acknowledge,
every time the application loads, that its results are to be checked.
The dialog has one enabled button, Quit, and a checkbox that enables
Continue; the launcher shows it after the window is built and exits if
it is refused; the API and the tests' window fixture never meet it.
"""

from __future__ import annotations

from PySide6.QtWidgets import QDialog

from visualdynamics import __version__
from visualdynamics.gui.disclaimer import ACKNOWLEDGMENT, HERTZFORGE_URL, TEXT, Disclaimer


def test_the_version_says_alpha():
    assert 'a' in __version__ and __version__.startswith('0.1.0'), \
        'the stage is in the version itself, so every reader agrees'
    assert __version__ in TEXT and 'alpha release' in TEXT
    assert 'verified by independent means' in TEXT
    assert 'contact@visualdynamics.org' in TEXT


def test_the_notice_says_what_the_alpha_promises_about_project_files():
    """Brandon, 2026-10-09: `.vdyn` is the project file and stays it;
    ESCDF is imported and exported beside it, and the promise to open
    every earlier file waits for the first release that is not an
    alpha. The switch to ESCDF the notice used to announce is not the
    plan, and is not said anywhere a user reads."""
    assert '.vdyn' in TEXT and 'may still change' in TEXT
    assert 'not an alpha' in TEXT
    assert 'next alpha' not in TEXT and 'save it again' not in TEXT


def test_continue_needs_the_acknowledgment(qt_app):
    dialog = Disclaimer()
    assert dialog.acknowledged.text() == ACKNOWLEDGMENT
    assert not dialog.continue_button.isEnabled()
    assert dialog.quit_button.isEnabled(), 'the one way out without reading'
    # Enter reaches the default button whether or not it is enabled:
    # the acknowledgment is what admits, not the button's state
    dialog.accept()
    assert dialog.result() != QDialog.DialogCode.Accepted
    dialog.acknowledged.setChecked(True)
    assert dialog.continue_button.isEnabled()
    dialog.accept()
    assert dialog.result() == QDialog.DialogCode.Accepted


def test_quit_is_a_refusal(qt_app):
    dialog = Disclaimer()
    dialog.acknowledged.setChecked(True)
    dialog.reject()
    assert dialog.result() == QDialog.DialogCode.Rejected


def test_the_launcher_exits_when_the_notice_is_refused(qt_app, monkeypatch):
    """`main` shows the notice after the window is built and returns
    without running the event loop when it is refused; `--no-disclaimer`
    skips it for a script that has read this."""
    from PySide6.QtWidgets import QWidget

    from visualdynamics import gui
    from visualdynamics.gui import disclaimer, main_window

    class Window(QWidget):
        """What `main` builds, without a 3-D view: the real one under
        the offscreen platform is the fixture's `offscreen_3d=True`
        window, and `main` builds the real one."""

        def import_path(self, _path):
            pass

    monkeypatch.setattr(main_window, 'MainWindow', Window)
    _forget(disclaimer)
    shown = []
    monkeypatch.setattr(disclaimer, 'acknowledged',
                        lambda parent=None: (shown.append(parent), False)[1])
    monkeypatch.setattr(qt_app, 'exec', lambda: 99)
    assert gui.main([]) == 0, 'refused: the application exits'
    assert len(shown) == 1 and shown[0] is not None, 'shown over the window'
    monkeypatch.setattr(disclaimer, 'acknowledged',
                        lambda parent=None: (shown.append(parent), True)[1])
    assert gui.main([]) == 99, 'acknowledged: the event loop runs'
    _forget(disclaimer)
    assert gui.main(['--no-disclaimer']) == 99
    assert len(shown) == 2, 'the flag skips the notice'


def _forget(disclaimer):
    """No version acknowledged yet, in the tests' own preference store."""
    store = disclaimer.settings()
    store.remove(disclaimer.KEY)
    store.sync()


def test_the_notice_comes_once_for_each_version(qt_app, monkeypatch):
    """Shown on the first launch of a version and not again until the
    version changes (Brandon, 2026-10-21: every launch was tiresome). A
    refusal records nothing, so the next launch asks again."""
    from PySide6.QtWidgets import QWidget

    from visualdynamics import gui
    from visualdynamics.gui import disclaimer, main_window

    class Window(QWidget):
        def import_path(self, _path):
            pass

    monkeypatch.setattr(main_window, 'MainWindow', Window)
    monkeypatch.setattr(qt_app, 'exec', lambda: 99)
    _forget(disclaimer)
    answers = []

    def answer(said):
        monkeypatch.setattr(disclaimer, 'acknowledged',
                            lambda parent=None: (answers.append(said), said)[1])

    answer(False)
    assert gui.main([]) == 0 and len(answers) == 1
    assert disclaimer.needed(), 'a refusal is not an acknowledgment'
    answer(True)
    assert gui.main([]) == 99 and len(answers) == 2
    assert gui.main([]) == 99 and len(answers) == 2, 'the same version asks once'
    monkeypatch.setattr(disclaimer, '__version__', '0.1.0a999')
    assert disclaimer.needed()
    assert gui.main([]) == 99 and len(answers) == 3, 'a new version asks again'
    _forget(disclaimer)


def test_a_pre_release_sorts_below_its_release():
    from visualdynamics.update import newer, parse_version

    assert parse_version('0.1.0a1') < parse_version('0.1.0')
    assert parse_version('0.1.0a1') < parse_version('0.1.0a2') \
        < parse_version('0.1.0b1') < parse_version('0.1.0rc1') \
        < parse_version('0.1.0') < parse_version('0.1.1a1')
    assert newer('0.1.0a10', '0.1.0a9'), (
        'the stage number is a number: a text compare puts a10 below a9, '
        'and 0.1.0a10 is the first release where that could bite')
    assert newer('0.1.0', '0.1.0a1'), 'the first non-alpha is the upgrade'
    assert not newer('0.1.0a1', '0.1.0')
    assert parse_version('malformed') == parse_version('nonsense'), \
        "a letter that is not a stage tag is not one ('a' in 'malformed')"


def test_the_notice_says_development_moved_to_hertzforge():
    assert 'moved to Hertzforge' in TEXT
    assert f'href="{HERTZFORGE_URL}"' in TEXT
    assert HERTZFORGE_URL == 'https://hertzforge.com'


def test_the_file_menu_opens_hertzforge(window, monkeypatch):
    from PySide6.QtGui import QDesktopServices

    opened = []
    monkeypatch.setattr(QDesktopServices, 'openUrl',
                        lambda url: opened.append(url.toString()) or True)
    assert window.hertzforge_action.text() == 'Visit &Hertzforge...'
    window.hertzforge_action.trigger()
    assert opened == ['https://hertzforge.com']
