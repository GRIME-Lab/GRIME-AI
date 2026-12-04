from typing import Callable, Optional, Tuple, List
from PyQt5.QtGui import QPixmap, QImage

from .usgs_service import USGSService
from .usgs_types import CameraInfo
from appcore.dialogs.api_keys import APIKeyManager

# Progress callback signature: (index, total, label)
ProgressFn = Callable[[int, int, Optional[str]], None]


# ======================================================================================================================
# ======================================================================================================================
# ===   ===   ===   ===   ===   ===   ===            class USGSClient            ===   ===   ===   ===   ===   ===   ===
# ======================================================================================================================
# ======================================================================================================================
class USGSClient:
    """
    Thin façade for GUI code.
    Wraps USGSService and converts raw results into Qt‑friendly objects
    (e.g. QPixmap) or legacy string lists for listboxes.
    """

    # ------------------------------------------------------------------------
    # ------------------------------------------------------------------------
    def __init__(self, service: Optional[USGSService] = None):
        self._svc = service or USGSService()
        self._initialized = False
        try:
            _key = APIKeyManager().get_usgs_key() or ""
            self._svc.set_api_key(_key)
        except Exception as _e:
            print(f"[USGSClient] Could not load API key: {_e}")

    # ------------------------------------------------------------------------
    # ------------------------------------------------------------------------
    def initialize(self) -> None:
        """Initialize the underlying service (fetch camera dictionary)."""
        self._svc.initialize()
        self._initialized = True

    # ------------------------------------------------------------------------
    # ------------------------------------------------------------------------
    def fetch_cameras(self) -> dict:
        """Fetch the camera list without using it yet ({} on failure). Safe in a background thread."""
        return self._svc.fetch_cameras()

    # ------------------------------------------------------------------------
    # ------------------------------------------------------------------------
    def set_cameras(self, cam_dict: dict) -> None:
        """Use a camera list from fetch_cameras."""
        self._svc.set_cameras(cam_dict)
        self._initialized = True

    # ------------------------------------------------------------------------
    # ------------------------------------------------------------------------
    def set_api_key(self, key) -> None:
        """Update the USGS API key at runtime (called from MainWindow after dialog save)."""
        self._svc.set_api_key(key or "")

    # ------------------------------------------------------------------------
    # ------------------------------------------------------------------------
    def set_endpoint(self, endpoint) -> None:
        """Update the NIMS API endpoint at runtime (called from MainWindow after dialog save)."""
        self._svc.set_endpoint(endpoint or "")

    # ------------------------------------------------------------------------
    # ------------------------------------------------------------------------
    def set_show_hidden(self, show: bool) -> None:
        """Include or exclude hidden cameras in the site list."""
        self._svc.set_show_hidden(show)

    # ------------------------------------------------------------------------
    # ------------------------------------------------------------------------
    def toggle_show_hidden(self) -> bool:
        """Flip hidden-camera visibility. Returns the new state (True = shown)."""
        new_state = not self._svc.show_hidden()
        self._svc.set_show_hidden(new_state)
        return new_state

    # ------------------------------------------------------------------------
    # ------------------------------------------------------------------------
    def is_hidden(self, cam_id: str) -> bool:
        """True if the camera is flagged hidden by USGS."""
        return self._svc.is_hidden(cam_id)

    # ------------------------------------------------------------------------
    # ------------------------------------------------------------------------
    def get_sites(self) -> List[str]:
        """Return a sorted list of site/camera IDs."""
        return self._svc.camera_list()

    # ------------------------------------------------------------------------
    # ------------------------------------------------------------------------
    def get_camera_info_lines(self, cam_id: str) -> List[str]:
        """
        Return formatted info lines for a site.
        Keeps the old 'list of strings' format so MainWindow can
        populate listboxes without change.
        """
        info: CameraInfo = self._svc.camera_info(cam_id)
        lines = []
        if info.cam_name:
            lines.append(f"camName: {info.cam_name}")
        if info.cam_id:
            lines.append(f"camId: {info.cam_id}")
        if info.nwis_id:
            lines.append(f"nwisId: {info.nwis_id}")
        if info.lat is not None:
            lines.append(f"lat: {info.lat}")
        if info.lng is not None:
            lines.append(f"lng: {info.lng}")
        if info.tz:
            lines.append(f"tz: {info.tz}")
        if info.description:
            lines.append(f"camDesc: {info.description}")
        return lines or ["No information available for this site."]

    # ------------------------------------------------------------------------
    # ------------------------------------------------------------------------
    def get_image_date_range(self, cam_id: str, list_keys: int, timeout_s: float):
        """(first image UTC, newest image UTC) for a camera; see USGSService.image_date_range."""
        return self._svc.image_date_range(cam_id, list_keys, timeout_s)

    # ------------------------------------------------------------------------
    # ------------------------------------------------------------------------
    def get_camera_tz(self, cam_id: str) -> Optional[str]:
        """The camera's time zone name (e.g. 'US/Central'), or None."""
        return self._svc.camera_info(cam_id).tz

    # ------------------------------------------------------------------------
    # ------------------------------------------------------------------------
    def get_latest_pixmap(self, site_name: str) -> Tuple[int, Optional[QPixmap]]:
        """
        Return (error_code, QPixmap) for the latest image.
        error_code = 0 if ok, 404 if not found.
        """
        latest = self._svc.latest_image(site_name)
        if latest.error_code == 404 or latest.content is None:
            return 404, None
        pix = QPixmap()
        pix.loadFromData(latest.content)
        return 0, pix

    # ------------------------------------------------------------------------
    # ------------------------------------------------------------------------
    def image_count(
        self,
        site_name,
        start_date,
        end_date,
        start_time,
        end_time,
        progress: Optional[ProgressFn] = None
    ) -> int:
        """Return number of images available in the given date/time range."""
        return self._svc.image_count(site_name, start_date, end_date, start_time, end_time, progress)

    # ------------------------------------------------------------------------
    # ------------------------------------------------------------------------
    def download_images(
        self,
        site_name,
        start_date,
        end_date,
        start_time,
        end_time,
        folder: str,
        progress: Optional[ProgressFn] = None,
        cancel_check=None
    ) -> Tuple[int, int]:
        """
        Download images for a site into the given folder.
        Returns (downloaded_count, missing_count).
        """
        return self._svc.download_images(site_name, start_date, end_date, start_time, end_time, folder, progress=progress, cancel_check=cancel_check)

    # ------------------------------------------------------------------------
    # ------------------------------------------------------------------------
    def download_images_from_list(
        self,
        site_name: str,
        names: List[str],
        folder: str,
        progress: Optional[ProgressFn] = None
    ) -> Tuple[int, int]:
        """
        Download a pre-filtered list of image filenames.
        Called by USGS_HIVIS.download_images() after timezone-aware filtering
        has already been applied by get_image_count().
        """
        return self._svc.download_images_from_list(site_name, names, folder, progress)

    # ------------------------------------------------------------------------
    # ------------------------------------------------------------------------
    def get_available_parameters(self, cam_id: str) -> List[dict]:
        """Return available NWIS time series parameters for the site."""
        info: CameraInfo = self._svc.camera_info(cam_id)
        return self._svc.get_available_parameters(info.nwis_id)

    # ------------------------------------------------------------------------
    # ------------------------------------------------------------------------
    def get_midday_image(self, site_name: str, window_hours: float, search_days: int,
                         list_keys: int, timeout_s: float) -> Tuple[int, Optional[QImage], bool]:
        """
        Same as get_midday_pixmap, but returns a QImage, which (unlike QPixmap) may be made in a
        background thread. Convert it with QPixmap.fromImage on the GUI thread.
        """
        info = self._svc.camera_info(site_name)
        latest, is_midday = self._svc.midday_image(site_name, info.tz, window_hours, search_days,
                                                   list_keys, timeout_s)
        if latest.error_code == 404 or latest.content is None:
            return 404, None, False
        img = QImage()
        img.loadFromData(latest.content)
        return (0, img, is_midday) if not img.isNull() else (404, None, False)

    # ------------------------------------------------------------------------
    # ------------------------------------------------------------------------
    def get_midday_pixmap(self, site_name: str, window_hours: float, search_days: int,
                          list_keys: int, timeout_s: float) -> Tuple[int, Optional[QPixmap], bool]:
        """
        Return (error_code, QPixmap, is_midday).
        is_midday=True if a midday window image was found,
        False if fell back to latest image. See USGSService.midday_image.
        """
        info = self._svc.camera_info(site_name)
        latest, is_midday = self._svc.midday_image(site_name, info.tz, window_hours, search_days,
                                                   list_keys, timeout_s)
        if latest.error_code == 404 or latest.content is None:
            return 404, None, False
        pix = QPixmap()
        pix.loadFromData(latest.content)
        return 0, pix, is_midday

    # ------------------------------------------------------------------------
    # ------------------------------------------------------------------------
    def fetch_list_of_images(self, site_name: str, after: str, before: str) -> str:
        """Raw listFiles response (JSON text) for a site; after/before are '&after=...' and '&before=...'."""
        return self._svc._fetch_list_of_images(site_name, after, before)

    # ------------------------------------------------------------------------
    # ------------------------------------------------------------------------
    def reformat_file(self, input_path: str, output_path: str) -> None:
        """Convert an NWIS RDB text file to CSV."""
        return self._svc._reformat_file(input_path, output_path)

    # ------------------------------------------------------------------------
    # ------------------------------------------------------------------------
    def fetch_stage_and_discharge(
        self,
        nwis_id,
        site_name,
        start_date,
        end_date,
        start_time,
        end_time,
        folder: str
    ) -> Tuple[str, str]:
        """
        Fetch the site's instantaneous sensor data (stage, discharge and the rest) from the
        USGS Water Data API. Returns (json_path, csv_path); see USGSService.fetch_stage_and_discharge.
        """
        return self._svc.fetch_stage_and_discharge(nwis_id, site_name, start_date, end_date, start_time, end_time, folder)
