"""The live training status line reads the trainer's console output."""

import io

from kohya_gui.class_command_executor import drain_stream_to_buffer
from kohya_gui.training_status import TrainingStatus, format_duration


def _fed(*frames):
    status = TrainingStatus()
    status.reset(running=True)
    for frame in frames:
        status.feed(frame)
    return status


def test_idle_until_a_run_starts():
    status = TrainingStatus()
    assert status.state == "idle"
    assert "Idle" in status.render_html()


def test_training_bar_gives_step_loss_speed_and_time_left():
    status = _fed(
        "running training",
        "epoch 2/10",
        "steps:  25%|██▌       | 1066/4266 [10:01<30:05,  1.77it/s, avr_loss=0.0912]",
    )
    snap = status.snapshot()
    assert snap["phase"] == "Training"
    assert snap["epoch"] == (2, 10)
    assert snap["loss"] == "0.0912"
    assert snap["bar"] == {
        "n": 1066,
        "total": 4266,
        "eta": 30 * 60 + 5,
        "rate": "1.77it/s",
    }
    page = status.render_html()
    for text in (
        "epoch 2/10",
        "step 1066/4266 (25.0%)",
        "loss 0.0912",
        "1.77it/s",
        "left 30:05",
    ):
        assert text in page
    assert 'data-title="25% Training"' in page


def test_latent_cache_bar_and_log_phases():
    status = _fed(
        "\x1b[2m12:00:01\x1b[0m  load StableDiffusion checkpoint: /m/v6.safetensors",
    )
    assert status.snapshot()["phase"] == "Loading model"
    status.feed(
        "caching latents:  40%|████      | 400/1000 [00:20<00:30, 20.00img/s, 512x512 x16]"
    )
    snap = status.snapshot()
    assert snap["phase"] == "Caching latents" and snap["bar"]["n"] == 400
    assert snap["loss"] is None


def test_partial_frame_counts_only_as_a_progress_bar():
    status = _fed()
    status.feed("12:00:01  half a log li", partial=True)
    assert status.snapshot()["message"] == ""
    status.feed("steps:   1%|          | 1/100 [00:01<01:39,  1.00it/s]", partial=True)
    assert status.snapshot()["bar"]["n"] == 1


def test_finish_states():
    for code, stopped, state in (
        (0, False, "Finished"),
        (1, False, "Failed (exit code 1)"),
        (-9, True, "Stopped"),
    ):
        status = _fed(
            "steps: 100%|██████████| 4/4 [00:03<00:00,  1.02it/s, avr_loss=1.09]"
        )
        status.finish(code, stopped)
        assert state in status.render_html()


def test_drain_reports_lines_and_the_bar_being_drawn():
    frames = []
    raw = b"hello\nsteps:  50%|#    | 2/4 [00:01<00:01,  1.0it/s]\rsteps:  75%|##   | 3/4 [00:02<00:01,  1.0it/s]"
    drain_stream_to_buffer(
        io.BytesIO(raw),
        [],
        on_frame=lambda text, partial: frames.append((text, partial)),
    )
    assert ("hello", False) in frames
    assert frames[-1][0].startswith("steps:  75%") and frames[-1][1] is True


def test_format_duration():
    assert format_duration(65) == "1:05"
    assert format_duration(3725) == "1:02:05"
    assert format_duration(None) == "?"


def test_failure_shows_the_trainer_error_not_the_launcher_wrapper():
    status = _fed(
        "AssertionError: min_bucket_reso must be equal or less than resolution / min_bucket_resoは最小解像度",
        "    raise subprocess.CalledProcessError(returncode=process.returncode, cmd=cmd)",
        "subprocess.CalledProcessError: Command '[...]' returned non-zero exit status 1.",
    )
    status.finish(1, False)
    page = status.render_html()
    assert "min_bucket_reso must be equal or less than resolution<" in page
    assert "CalledProcessError" not in page
