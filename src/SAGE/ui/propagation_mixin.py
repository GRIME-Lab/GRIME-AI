# SAGE/ui/propagation_mixin.py
# Contributed by Blade Vision Systems, LLC.
"""
Cluster-driven propagation, lifted out of MainWindow.

This is a mixin rather than a standalone class: the methods are unchanged and
still use self.controller, self.sidebar, self.filmstrip and the rest. Splitting
it into a separate object would have meant threading a dozen references through
a constructor for no benefit -- the point of the move is that main_window.py was
approaching 2,900 lines and doing five unrelated jobs, not that propagation
needs to be independently instantiable.

What lives here:
  _strip_names / _current_mask_bool   reading the current annotation state
  _grid_from_rgb / _build_color_model fitting the supervised colour model
  _derive_for_next                    prompt derivation for one frame
  _on_derive_prompts                  the Derive button (no SAM2)
  _propagate_frames                   the Propagate buttons (SAM2, staged)
  _on_accept_staged / _on_discard_staged   committing or dropping a batch
"""
import os
import copy

import numpy as np
from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import QMessageBox, QApplication

from SAGE.utils.image_io import load_image_rgb
from SAGE.utils.coco_buffer import CocoBuffer
from SAGE.ui import cluster_propagate as cprop


def _trace(msg):
    """Print and flush immediately.

    A hard native abort (Windows 0xC0000409) kills the process without
    unwinding, so anything sitting in stdio buffers is lost -- which is why
    the log appears to stop one step before the real crash site. Flushing on
    every line means the last line printed IS the last line reached.
    """
    print(f"[trace] {msg}", flush=True)


class PropagationMixin:
    """Propagation behaviour for MainWindow. Requires the host to provide
    controller, sidebar, filmstrip, cluster_strip, propagate_panel,
    folder_edit, image_np, current_image_path, mask_store, _staged_masks,
    _coco_buffer, and _update_canvas()."""

    def _strip_names(self):
        from SAGE.ui.filmstrip import ROLE_NAME
        return [self.filmstrip.item(i).data(ROLE_NAME)
                for i in range(self.filmstrip.count())]

    def _current_mask_bool(self, label=None):
        """Union of masks for a label (default: the active one)."""
        if self.controller is None:
            return None
        if label is None:
            label = self.sidebar.get_active_label()
        ms = [m for m in self.controller.masks
              if m.get("label") == label and m.get("mask") is not None]
        if not ms:
            return None
        out = np.zeros_like(ms[0]["mask"], dtype=bool)
        for m in ms:
            out |= m["mask"].astype(bool)
        return out

    def _propagatable_labels(self):
        """Labels with real masks on the open frame, in label-ID order.

        "Other" is excluded: it is a generated complement of everything else,
        not an annotated object, so it is recomputed after the real labels
        land rather than propagated in its own right.
        """
        if self.controller is None:
            return []
        present = {m.get("label") for m in self.controller.masks
                   if m.get("mask") is not None and not m.get("is_fill")}
        present.discard("Other")
        order = {n: i for n, i in self.sidebar.get_label_classes_with_ids()}
        return sorted((l for l in present if l),
                      key=lambda l: (order.get(l, 10**6), l))

    def _labels_for(self, path):
        """Cluster map for one image at the strip's sample resolution, using
        whatever colour space / K the strip is currently set to."""
        from SAGE.ui.cluster_filmstrip import cluster_image
        s = self.cluster_strip.strip
        return cluster_image(path, s.space, s.k)

    def _grid_from_rgb(self, rgb, sample_w=None):
        """Subsample an RGB array to the working grid and convert to the
        strip's colour space. Nearest-index, never averaged: a small feature
        must keep its own colour."""
        from SAGE.ui.cluster_filmstrip import CLUSTER_SAMPLE_W
        H, W = rgb.shape[:2]
        w = int(sample_w or CLUSTER_SAMPLE_W)
        w = max(8, min(w, W))
        h = max(1, int(H * w / W))
        yi = (np.arange(h) * H // h).clip(0, H - 1)
        xi = (np.arange(w) * W // w).clip(0, W - 1)
        sub = rgb[yi][:, xi][..., :3].astype(np.float64) / 255.0
        p = self.propagate_panel.params()
        feats = cprop.build_features(
            sub, self.cluster_strip.strip.space,
            use_texture=p.get("use_texture", True),
            texture_weight=p.get("texture_weight", 2.0))
        return feats, (W / w, H / h)

    def _build_color_model(self, mask_bool, label=None):
        """Fit the target/background colour model on the CURRENT frame using
        the user's own mask as supervision.

        This replaces clustering the frame and guessing which cluster is the
        target. When two scene elements share a colour -- a teal sky and blue
        water -- no unsupervised cluster can separate them, but centres fitted
        inside vs outside the mask can.
        """
        if self.image_np is None or mask_bool is None:
            return None, "no image or mask"
        space, _scale = self._grid_from_rgb(self.image_np)
        lh, lw = space.shape[:2]
        mh, mw = mask_bool.shape[:2]
        yi = (np.arange(lh) * mh // lh).clip(0, mh - 1)
        xi = (np.arange(lw) * mw // lw).clip(0, mw - 1)
        small = mask_bool[yi][:, xi]
        if small.sum() < 16 or (~small).sum() < 16:
            return None, "mask covers almost all or almost none of the frame"
        p = self.propagate_panel.params()
        model = cprop.build_color_model(space, small,
                                        k_in=p["k_in"], k_out=p["k_out"])
        if model is None:
            return None, "could not fit colour model"
        return model, None

    def _derive_for_next(self, next_name, prev_mask, prev_fg=None, prev_bg=None,
                         model=None):
        """Steps 1-6. Returns (prompts, None) or (None, reason).

        The next frame is loaded through the SAME loader the canvas uses, so
        the working grid and the mask describe the same picture.
        """
        folder = self.folder_edit.text().strip()
        path = os.path.join(folder, next_name)
        try:
            nxt_rgb = load_image_rgb(path)
        except Exception as e:
            return None, f"could not load {next_name}: {e}"
        if nxt_rgb is None:
            return None, f"could not load {next_name}"
        if nxt_rgb.shape[:2] != prev_mask.shape[:2]:
            return None, (f"frame size {nxt_rgb.shape[:2]} differs from mask "
                          f"{prev_mask.shape[:2]}; cannot align")

        if model is None:
            model, err = self._build_color_model(prev_mask)
            if model is None:
                return None, err

        space, (sx, sy) = self._grid_from_rgb(nxt_rgb)
        lh, lw = space.shape[:2]
        mh, mw = prev_mask.shape[:2]
        yi = (np.arange(lh) * mh // lh).clip(0, mh - 1)
        xi = (np.arange(lw) * mw // lw).clip(0, mw - 1)
        small = prev_mask[yi][:, xi]

        th = max(1, lh // 3)
        prof = [float(small[:th].mean()), float(small[th:2 * th].mean()),
                float(small[2 * th:].mean())]
        self.propagate_panel.log_line(
            f"[{next_name}] grid {space.shape[:2]} from image {nxt_rgb.shape[:2]}; "
            f"mask top/mid/bottom = "
            f"{prof[0]*100:.2f}%/{prof[1]*100:.2f}%/{prof[2]*100:.2f}%; "
            f"target is {small.mean()*100:.2f}% of frame")

        p = self.propagate_panel.params()
        d = cprop.derive_prompts_supervised(
            space, model, small, prev_fg=prev_fg, prev_bg=prev_bg,
            max_neg=p["max_neg"], include_banks=p["include_banks"],
            scale=(sx, sy))
        d["_model"] = model
        return d, None

    def _on_derive_prompts(self):
        """Draw the prompts SAM2 *would* receive, without running it.

        Single-label by design: this is the diagnostic view, and overlaying
        prompts for several labels at once would make it unreadable. It uses
        the label selected in the sidebar. Propagate handles all labels.
        """
        mask = self._current_mask_bool()
        if mask is None:
            QMessageBox.information(self, "Preview points",
                "Annotate this frame first -- points are placed from a "
                "confirmed mask.")
            return
        names = self._strip_names()
        cur = os.path.basename(self.current_image_path or "")
        if cur not in names or names.index(cur) + 1 >= len(names):
            QMessageBox.information(self, "Preview points", "No next frame.")
            return
        nxt = names[names.index(cur) + 1]
        d, err = self._derive_for_next(nxt, mask)
        if err:
            self.propagate_panel.log_line(f"[{nxt}] {err}")
            return
        self.propagate_panel.log_line(f"[{nxt}] {cprop.summarize(d)}")

        # An empty derivation draws nothing, so say so explicitly rather than
        # leaving a blank canvas to be interpreted as a rendering failure.
        if d.get("degenerate"):
            QMessageBox.information(self, "Preview points",
                f"No points placed.\n\n{d['degenerate']}.\n\n"
                f"Clusters: target={d['water_clusters']} "
                f"background={d['nonwater_clusters']} "
                f"ambiguous={d['ambiguous_clusters']}")
            return
        if not d["fg"] and not d["bg"]:
            QMessageBox.information(self, "Preview points",
                "No points placed, so nothing is drawn.\n\n"
                f"Clusters: target={d['water_clusters']} "
                f"background={d['nonwater_clusters']} "
                f"ambiguous={d['ambiguous_clusters']}\n\n"
                "An empty target list means no cluster had enough of its "
                "pixels inside the mask. Lower the inside-mask threshold, or "
                "check the alignment warning in the log.")
            return

        # Force mask view: in cluster view the canvas shows the cluster map,
        # which makes it hard to judge whether a point landed on water.
        self._canvas_view = "annotations"
        self._load_new_image(nxt)
        self.controller.clear_points()
        for x, y in d["fg"]:
            self.controller.add_point(x, y, is_fg=True)
        for x, y in d["bg"]:
            self.controller.add_point(x, y, is_fg=False)
        self._update_canvas()

    def _propagate_frames(self, count):
        """Derive + run SAM2 for `count` frames, staging every result.

        Every label with masks on the starting frame is propagated, not just
        the active one. Each label gets its own colour model, fitted with the
        OTHER labels counted as background -- which makes those models sharper
        than a single-label run, since sediment is then an explicit negative
        for water rather than unlabelled space the model has to guess about.

        "Other" is excluded and regenerated per frame: it is a complement of
        everything else, so propagating it directly would be meaningless.
        """
        all_on_frame = sorted({m.get("label") for m in
                               (self.controller.masks if self.controller else [])
                               if m.get("mask") is not None})
        labels = self._propagatable_labels()
        self.propagate_panel.log_line(
            f"Masks on this frame: {all_on_frame}")
        self.propagate_panel.log_line(
            f"Eligible for propagation: {labels}")
        if not labels:
            QMessageBox.information(self, "Carry mask forward",
                "Annotate this frame first -- no labels have masks here.")
            return

        names = self._strip_names()
        cur = os.path.basename(self.current_image_path or "")
        if cur not in names:
            return
        i = names.index(cur)

        # Per-label state: starting mask, fitted model, carried prompts.
        state = {}
        for lb in labels:
            m = self._current_mask_bool(lb)
            if m is None or not m.any():
                self.propagate_panel.log_line(
                    f"[{lb}] skipped: no non-empty mask on this frame.")
                continue
            model, err = self._build_color_model(m, label=lb)
            if model is None:
                self.propagate_panel.log_line(f"[{lb}] skipped: {err}.")
                continue
            state[lb] = {"mask": m, "model": model, "fg": None, "bg": None,
                         "color": self.sidebar.get_color_for_label(lb),
                         "alive": True}
        if not state:
            self.propagate_panel.log_line("Cannot start: no usable colour model.")
            return
        self.propagate_panel.log_line(
            f"Propagating {len(state)} label(s): {', '.join(state)}")

        done = 0
        stop_reason = "completed"
        self._suppress_flush = True
        try:
            done, stop_reason = self._propagate_loop(
                count, names, i, state, done, stop_reason)
        finally:
            self._suppress_flush = False

        self.propagate_panel.log_line(
            f"Run finished after {done} frame(s): {stop_reason}.")
        if done < count:
            alive = [lb for lb, st in state.items() if st["alive"]]
            dead = [lb for lb, st in state.items() if not st["alive"]]
            QMessageBox.information(
                self, "Propagation stopped",
                f"Completed {done} of {count} requested frame(s).\n\n"
                f"Reason: {stop_reason}\n\n"
                f"Labels still running: {alive or 'none'}\n"
                f"Labels stopped: {dead or 'none'}\n\n"
                "The panel log and the console have the per-label detail.")

    def _propagate_loop(self, count, names, i, state, done, stop_reason):
        """The frame loop itself. Split out so the caller can guarantee the
        flush suppression is lifted even if this raises."""
        for step in range(count):
            if i + 1 + step >= len(names):
                stop_reason = "reached end of strip"
                break
            nxt = names[i + 1 + step]

            # Derive for every live label BEFORE loading the frame, so a
            # failure costs nothing and the frame is only opened once.
            derived = {}
            for lb, st in state.items():
                if not st["alive"]:
                    continue
                d, err = self._derive_for_next(nxt, st["mask"], st["fg"],
                                               st["bg"], model=st["model"])
                if err:
                    self.propagate_panel.log_line(f"[{nxt}][{lb}] {err}")
                    st["alive"] = False
                    continue
                if d.get("degenerate"):
                    self.propagate_panel.log_line(
                        f"[{nxt}][{lb}] stopped: {d['degenerate']}.")
                    st["alive"] = False
                    continue
                if not d["fg"]:
                    self.propagate_panel.log_line(
                        f"[{nxt}][{lb}] no positive prompts; this label stops here.")
                    st["alive"] = False
                    continue
                derived[lb] = d

            if not derived:
                stop_reason = f"{nxt}: no label produced prompts"
                break

            _trace(f"about to load {nxt}")
            self._load_new_image(nxt)
            _trace(f"loaded {nxt}; image={None if self.image_np is None else self.image_np.shape}")

            # Existing masks for the labels about to be propagated would own
            # those pixels, and SAM2 refuses to segment owned pixels -- the
            # symptom is "returned nothing" for every label. They are being
            # regenerated, so drop them; masks for other labels stay.
            if self.controller.masks:
                keep = [m for m in self.controller.masks
                        if m.get("label") not in derived]
                if len(keep) != len(self.controller.masks):
                    self.propagate_panel.log_line(
                        f"[{nxt}] replacing "
                        f"{len(self.controller.masks) - len(keep)} existing "
                        f"mask(s) for the propagated label(s).")
                    self.controller.masks = keep
                    self._mask_items_sig = None

            # Run each label in turn. Masks accumulate on the controller, so
            # clearing POINTS between labels is required but clearing masks
            # would throw away the previous label's result.
            produced = []
            for lb, d in derived.items():
                self.controller.clear_points()
                for x, y in d["fg"]:
                    self.controller.add_point(x, y, is_fg=True)
                for x, y in d["bg"]:
                    self.controller.add_point(x, y, is_fg=False)
                _trace(f"{lb}: {len(self.controller.fg_points)} fg / "
                       f"{len(self.controller.bg_points)} bg; "
                       f"fg[:3]={self.controller.fg_points[:3]} "
                       f"types={[type(v).__name__ for v in (self.controller.fg_points[0] if self.controller.fg_points else ())]}")
                _trace(f"{lb}: calling run_segmentation")
                entry = self.controller.run_segmentation(
                    label=lb, color=state[lb]["color"])
                _trace(f"{lb}: run_segmentation returned "
                       f"{'a mask' if entry else 'nothing'}")
                if not entry:
                    self.propagate_panel.log_line(
                        f"[{nxt}][{lb}] SAM2 returned nothing; label stops here.")
                    state[lb]["alive"] = False
                    continue
                produced.append(lb)
                self.propagate_panel.log_line(
                    f"[{nxt}][{lb}] {cprop.summarize(d)}")

            if not produced:
                stop_reason = f"{nxt}: no label segmented"
                break

            # Regenerate the complement now that the real labels are placed.
            try:
                self.controller.recompute_fill()
            except Exception:
                pass

            self._staged_masks[nxt] = copy.deepcopy(self.controller.masks)
            # Dot the thumbnail so a staged frame can be found in the strip
            # and reached by the annotated-frame navigation. Cleared again if
            # the batch is discarded.
            self.filmstrip.set_annotated(nxt, True)
            self.propagate_panel.add_staged(
                nxt, f"{len(produced)} label(s): {', '.join(produced)}")

            # Advance each label's state, and apply the runaway check per
            # label so one bad result does not stop the others.
            still_alive = False
            for lb in produced:
                new_mask = self._current_mask_bool(lb)
                if new_mask is None or not new_mask.any():
                    self.propagate_panel.log_line(
                        f"[{nxt}][{lb}] empty mask; label stops here.")
                    state[lb]["alive"] = False
                    continue
                prev_area = float(state[lb]["mask"].sum())
                new_area = float(new_mask.sum())
                ratio = new_area / max(prev_area, 1.0)
                frac = new_area / new_mask.size
                if ratio > 3.0 or ratio < 0.33 or frac > 0.90:
                    self.propagate_panel.log_line(
                        f"[{nxt}][{lb}] area changed {ratio:.2f}x (now "
                        f"{frac*100:.0f}% of frame); label stops here. "
                        f"Staged for review, not propagated further.")
                    state[lb]["alive"] = False
                    continue
                state[lb].update(mask=new_mask, fg=derived[lb]["fg"],
                                 bg=derived[lb]["bg"])
                still_alive = True

            done += 1
            self._update_canvas()
            QApplication.processEvents()

            if not still_alive:
                stop_reason = f"{nxt}: every label stopped"
                break

        return done, stop_reason

    def _on_accept_staged(self, names):
        """Commit only the checked frames."""
        folder = self.folder_edit.text().strip()
        if self._coco_buffer is None:
            self._coco_buffer = CocoBuffer(folder)
            self._coco_buffer.load()
        name_to_id = {n: i for n, i in self.sidebar.get_label_classes_with_ids()}
        self._coco_buffer.set_categories(
            self.sidebar.get_label_classes_with_ids())

        kept = 0
        for name in names:
            masks = self._staged_masks.get(name)
            if masks is None:
                continue
            path = os.path.join(folder, name)
            self.mask_store[path] = copy.deepcopy(masks)

            # Write straight into the buffer as well. mask_store alone is not
            # enough: _flush_current_to_buffer skips frames whose signature
            # matches what was loaded, which is exactly the case for a frame
            # restored from mask_store -- so navigating away would skip the
            # write and then pop mask_store, losing the masks entirely.
            try:
                img = load_image_rgb(path)
                h, w = img.shape[:2]
                self._coco_buffer.flush_image(name, masks, h, w, name_to_id)
            except Exception as e:
                self.propagate_panel.log_line(
                    f"  could not commit {name} to the buffer: {e}")
                continue

            self.filmstrip.set_annotated(name, True)
            kept += 1
        self.propagate_panel.log_line(
            f"Accepted {kept} frame(s); "
            f"{len(self._staged_masks) - kept} discarded.")
        self._staged_masks.clear()
        self.propagate_panel.clear_staged()
        # The open frame may have just been accepted; re-baseline it so a
        # later flush is not skipped as "unchanged".
        cur = os.path.basename(self.current_image_path or "")
        if cur in names and self.controller is not None:
            self._loaded_signature = None

    def _on_discard_staged(self):
        n = len(self._staged_masks)
        discarded = list(self._staged_masks)
        self._staged_masks.clear()
        # Recompute the dots from what is actually annotated, so a frame that
        # was already annotated before the run keeps its dot.
        self.filmstrip.set_annotated_set(self._annotated_image_names())
        # A discarded frame currently on screen must lose its masks too.
        cur = os.path.basename(self.current_image_path or "")
        if cur in discarded and self.controller is not None:
            self._load_new_image(cur)
        self.propagate_panel.clear_staged()
        self.propagate_panel.log_line(f"Discarded {n} staged frame(s).")

