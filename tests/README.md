# GRIME AI Test Catalog

Every GRIME AI test, what it checks, and the script it lives in. All scripts are in `tests/grime_ai/`; shared fixtures are in `tests/conftest.py`.

## test_coco_generator.py

Tests `coco_generator.py` (CocoGenerator): COCO annotation generation from image and mask pairs.

| Test | What it checks |
| --- | --- |
| test_extract_annotations_square | A square mask produces the expected annotation |
| test_annotation_ids_are_sequential | Annotation IDs are numbered in sequence |
| test_generate_instances_json_from_pairs | An instances JSON file is written from image and mask pairs |
| test_no_pairs_writes_nothing | No file is written when there are no pairs |

## test_exif_data.py

Tests `exifData.py` (EXIFData): reading EXIF date and time from small generated JPEG and PNG files.

| Test | What it checks |
| --- | --- |
| test_extract_datetime_from_exif | DateTimeOriginal is returned as a date and a time |
| test_extract_datetime_jpeg_without_date_defaults_to_epoch | A JPEG with no date returns 1970-01-01 00:00:00 |
| test_extract_datetime_png_defaults_to_epoch | A PNG (no EXIF) returns 1970-01-01 00:00:00 |
| test_get_original_datetime | get_original_datetime returns the raw EXIF date string |
| test_get_original_datetime_missing_raises | get_original_datetime raises KeyError when the date is missing |
| test_extract_exif_data_collects_tags | extractEXIFData collects the filename, header and tags |
| test_pil_get_exif_decodes_tag_names | PIL_get_exif turns numeric tag IDs into names |

## test_fft_utils.py

Tests `utils/fft_utils.py`: FFT utilities used for blur triage and texture features.

| Test | What it checks |
| --- | --- |
| test_spectrum_rejects_color_image | The spectrum function refuses a color image |
| test_spectrum_has_zero_dc | The DC term of the spectrum is zero |
| test_blur_score_of_flat_image_is_zero | A flat image scores 0 |
| test_blur_score_is_between_zero_and_one | Blur scores stay between 0 and 1 |
| test_blurred_image_scores_lower_than_sharp | A blurred image scores lower than the sharp original |
| test_blur_score_independent_of_brightness_scaling | Scaling brightness does not change the score |
| test_radial_profile_length | The radial profile has the expected length |
| test_ring_power_scores_match_direct_score | Scoring from ring powers equals the direct score at that frequency |
| test_flag_blurry_flags_outliers | Blurry outliers in a set are flagged |
| test_choose_cutoff_falls_back_with_too_few_images | The cutoff falls back to the default when there are too few images |

## test_gap_report.py

Tests `reporting/gap_report.py`: timestamp parsing, capture cadence and missing-image detection for downloads.

| Test | What it checks |
| --- | --- |
| test_parse_timestamp_formats | Each supported filename timestamp format parses |
| test_parse_timestamp_rejects_unrecognized_name | An unrecognized filename is rejected |
| test_resolve_usgs_tz | USGS time zones resolve correctly |
| test_analyze_finds_missing_slots | A missing hourly capture is found (12:00 on day 2 of 3) |
| test_analyze_reports_missing_day | A missing day is reported |
| test_analyze_absorbs_clock_jitter | Captures a few seconds off schedule still land in their slots |
| test_analyze_rejects_folder_without_timestamps | A folder with no timestamped files is rejected |

## test_green_image_generator.py

Tests `GreenImageGenerator.py` against `vegetation_indices.py`: greenness edge-case test images and their expected values.

| Test | What it checks |
| --- | --- |
| test_every_case_is_generated | Every edge case produces an image |
| test_image_modes_and_sizes | Images have the expected color modes and sizes |
| test_expected_values_match_get_greenness | The spreadsheet's expected GCC, NDVI and RGI equal what GRIME AI computes |
| test_reference_color_detects_red_blue_swap | Reading the reference color in BGR order changes NDVI and RGI |
| test_expected_indices | Each case's indices equal the expected values |

## test_image_organizer.py

Tests `image_organizer.py`: metadata reading, file naming, renaming, the CSV log and revert, on generated images.

| Test | What it checks |
| --- | --- |
| test_xp_round_trip | Windows XP text fields encode and decode back unchanged |
| test_decode_xp_types | XP decoding handles bytes lists, strings and bad types |
| test_parse_xmp_for_fields | XMP title, subject, comments, tags and rights are read |
| test_parse_xmp_bad_xml_returns_empty_fields | Broken XMP returns empty fields |
| test_read_xmp_chunks | The XMP block is found in a file, or None when absent |
| test_read_image_metadata | Date, title, tags, copyright and site information are read from EXIF |
| test_read_image_metadata_no_exif | An image without EXIF returns empty values |
| test_iter_images_filters_and_recurses | Only image files are listed, with and without subfolders |
| test_scan_for_datetime_presence | Images are split into dated and undated |
| test_scan_for_datetime_presence_missing_folder | A missing folder raises FileNotFoundError |
| test_move_files_to_subfolder_avoids_overwrite | Undated files move to _NoDateTaken_ without overwriting |
| test_estimate_minute_collision_count | Same-minute collisions are counted |
| test_make_filename | New names follow date, time, site and seconds settings |
| test_choose_dt_prefers_metadata_then_mtime | The EXIF date is used, else the file modified time |
| test_suffix_helpers | Resolution and counter suffixes are added correctly |
| test_get_image_size_safe | Image size is read, or (0, 0) when unreadable |
| test_safe_rename | A file already at its name is unchanged; a taken name gets _001 |
| test_excel_hyperlink_escapes_quotes | Excel HYPERLINK formulas escape quotes |
| test_compose_final_comments | Comments, title and site information combine correctly |
| test_collect_unique_tags_case_insensitive_sorted | Tags are deduplicated ignoring case and sorted |
| test_infer_exact_tags_from_filename | Animal tags are found in filenames, including real USGS and PhenoCam names |
| test_infer_tags_white_tailed_deer_spelled_out | "White-tailed Deer" spelled out in a filename is tagged |
| test_write_metadata_fields_and_copyright_and_keywords | Title, comments, site information, copyright and keywords are written |
| test_write_metadata_fields_only_writes_given_fields | Only the fields passed are written |
| test_writes_skip_png | PNG files are not modified |
| test_write_comments_and_clear_title | Comments are combined and the title is cleared |
| test_organize_images_renames_writes_and_logs | A full run renames, writes metadata and logs each file's status |
| test_organize_images_rerun_reports_unchanged | A second run reports files as unchanged |
| test_organize_images_resolution_suffix_on_collision | A name collision adds the resolution suffix |
| test_organize_images_counter_increments | Repeated collisions count up _02, _03 |
| test_organize_images_uses_mtime_when_no_date | Undated files are named from the modified time |
| test_organize_images_logs_moved_missing | Files moved for having no date are logged |
| test_organize_images_errors | A missing or empty folder raises an error |
| test_organize_images_rename_failure_is_logged | A failed rename is logged and the file is left in place |
| test_revert_restores_original_names | Revert restores the original names, including subfolders |
| test_revert_conflict_moves_aside | A file blocking the original name causes a move to _revert_conflicts |
| test_revert_missing_file_reported | A missing renamed file is reported |
| test_revert_relative_names_fallback | A log without full paths reverts by name |
| test_revert_unreadable_log | An unreadable log is reported |
| test_revert_leaves_moved_no_date_rows_alone | Revert leaves files moved for having no date where they are |
| test_source_has_no_invalid_escapes | The source compiles with no invalid escape warnings |

## test_image_quality.py

Tests `ImageQualityCheck.py` (ImageQualityAnalyzer): image-quality triage on synthetic images with known defects.

| Test | What it checks |
| --- | --- |
| test_nominal_image | A good image is reported as Nominal |
| test_too_dark | A dark image is flagged Too Dark |
| test_too_light | A bright image is flagged Too Bright |
| test_brightness_of_uniform_image | Brightness of a uniform image equals its gray level |
| test_low_contrast | A low-contrast image is flagged |
| test_exposure_clipping_fraction | The fraction of clipped pixels is measured correctly |
| test_laplacian_flags_blurred_image | The Laplacian check flags a blurred image |
| test_color_imbalance | A color imbalance is detected |
| test_focus_roi_crops_blur_region | Blur is measured only inside the focus ROI |
| test_fft_blur_skipped_with_too_few_images | FFT blur is skipped when the folder has too few images |
| test_fft_blur_flags_blurred_images_in_folder | FFT blur flags the blurred frames in a fixed-camera folder |

## test_seasonal_holdout.py

Tests `ml_core/seasonal_dropout.py`: season assignment and season hold-out filtering for leave-one-season-out validation.

| Test | What it checks |
| --- | --- |
| test_meteorological_seasons | Dates map to meteorological seasons |
| test_astronomical_seasons | Dates map to astronomical seasons |
| test_extract_date_from_usgs_filename | The date is read from a USGS filename |
| test_unparseable_filename_returns_none | Filenames without a date return None |
| test_unparseable_images_are_kept | Images without a date are kept, not dropped |
| test_filter_seasons_partitions_by_season | Images are split into held-out and kept seasons |

## test_texture_and_entropy.py

Tests `Texture.py` and `ROI_Analyzer.py`: texture features and Shannon entropy on images with known values.

| Test | What it checks |
| --- | --- |
| test_entropy_of_constant_image_is_zero | A constant image has 0 bits of entropy |
| test_entropy_of_two_equal_levels_is_one_bit | Two equal gray levels give 1 bit |
| test_entropy_of_all_256_levels_is_eight_bits | All 256 levels equally give 8 bits |
| test_entropy_of_empty_region_is_zero | An empty region gives 0 |
| test_glcm_features_of_constant_image | GLCM features of a constant image take their known values |
| test_glcm_contrast_of_checkerboard | GLCM contrast of a checkerboard matches the known value |
| test_glcm_accepts_color_image | GLCM accepts a color image |
| test_lbp_histogram_is_a_density | The LBP histogram sums to 1 |
| test_fourier_texture_length | The Fourier texture vector has the expected length |

## test_timestamp_utils.py

Tests `TimeStamp_Utils.py`: date and time extraction from image filenames, including real USGS (Missouri River at Hermann) and PhenoCam names.

| Test | What it checks |
| --- | --- |
| test_camera_pattern_matches | Raspberry Pi, Reconyx and GaugeCam names give the right date and time |
| test_camera_pattern_uses_basename_only | A date in the folder name is ignored |
| test_camera_pattern_invalid_date_returns_none | An impossible date in a camera name returns None |
| test_camera_pattern_no_match | Other formats do not match the camera patterns |
| test_extract_date_from_filename | extractDateFromFilename handles PBT, USGS and camera formats |
| test_extract_date_from_real_usgs_filenames | Real USGS names give the right date and time |
| test_extract_date_real_usgs_with_folder | A real USGS name parses with its full folder path |
| test_extract_date_time_real_usgs_filenames | Real USGS names are detected as filename-dated and return ISO date and time |
| test_real_usgs_filenames_do_not_match_camera_patterns | Real USGS names are not mistaken for camera formats |
| test_extract_date_real_phenocam_date | Real PhenoCam names give the right date |
| test_extract_date_real_phenocam_keeps_time | Real PhenoCam names keep their time in extractDateFromFilename |
| test_extract_date_time_real_phenocam_time | Real PhenoCam names give the right time in extractDateTime |
| test_extract_date_time_real_phenocam_iso_date | Real PhenoCam dates come back in ISO form (2025-04-15) |
| test_extract_date_no_date_defaults_to_epoch | A name with no date returns 1970-01-01 |
| test_extract_date_out_of_range_month_defaults_to_epoch | Month 13 returns 1970-01-01 |
| test_extract_date_neon_keeps_time | NEON names keep their time |
| test_extract_date_usgs_format_1 | USGS format #1 from the code comments parses |
| test_extract_date_usgs_format_2 | USGS format #2 from the code comments parses |
| test_extract_date_impossible_day_defaults_to_epoch | February 30 returns 1970-01-01 instead of crashing |
| test_detect_date_time_source | Each format is assigned the right source: filename, camera pattern or EXIF |
| test_extract_date_time | extractDateTime returns ISO date and time for USGS and camera names |
| test_extract_date_time_neon_iso_date | NEON dates come back in ISO form |
| test_extract_date_time_falls_back_to_exif | Names with no date are read from EXIF |
| test_convert_to_iso_time | HHMMSS, HH_MM_SS and HH-MM-SS convert to HH:MM:SS |
| test_convert_to_iso_time_invalid_returns_message | An invalid time returns the error message |
| test_source_has_no_invalid_escapes | The source compiles with no invalid escape warnings |

## test_usgs_downloads.py

Tests `usgs/usgs_service.py`: USGS image downloads with a faked network.

| Test | What it checks |
| --- | --- |
| test_downloads_every_image_without_cancel | All images download and a gap report is written |
| test_cancel_mid_download_stops_at_next_image | Cancel stops before the next image |
| test_cancel_before_first_image_downloads_nothing | Cancel before starting downloads nothing |
| test_gap_report_written_after_cancel | The gap report is still written after a cancel |
| test_existing_images_are_skipped_and_not_counted | Files already on disk are skipped and not counted |
| test_failed_image_counted_as_missing | A failed download is counted as missing |
| test_progress_reported_for_each_image | Progress is reported for every image |
| test_download_images_uses_cached_list_and_honors_cancel | The cached image list is reused and cancel is honored |

## test_vegetation_indices.py

Tests `vegetation_indices.py`: greenness indices on solid-color images with known answers.

| Test | What it checks |
| --- | --- |
| test_gcc_solid_color | GCC of solid colors equals the known value |
| test_gcc_black_image_is_zero | An all-black image gives GCC 0 instead of dividing by zero |
| test_gcc_independent_of_image_size | GCC does not depend on image size |
| test_gli_formula | GLI matches its formula |
| test_exg_formula_uses_chromatic_coordinates | ExG uses chromatic coordinates |
| test_vari_formula | VARI matches its formula |
| test_grayscale_image_returns_failure_value | A grayscale image records -999 instead of crashing |
| test_rgba_image_ignores_alpha | The alpha channel is ignored |
| test_one_pixel_wide_images | One-pixel-wide images are handled |
| test_zero_denominator_records_failure_value | A zero denominator records -999 |
| test_ndvi_and_rgi_reference_values | NDVI and RGI match reference values |
