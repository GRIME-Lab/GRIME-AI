# GRIME AI Test Catalog

Every GRIME AI test, what it checks, and the script it lives in. All scripts are in `tests/grime_ai/`; shared fixtures are in `tests/conftest.py`; test data files are in `tests/grime_ai/data/`. Tests that use the `user_root` fixture run in a temporary GRIME-AI folder, never the real one.

## test_annotation_analyzer_tab.py

Tests `dialogs/ML_image_processing/annotation_analyzer_tab.py`: finding every instances_default.json under a root folder, moving files between Available and Selected, Reset, the Analyze button, the unique category sets found, and the Excel workbook of categories per dataset.

| Test | What it checks |
| --- | --- |
| test_browse_finds_every_annotation_file | Browsing finds every instances_default.json under the root, sorted; a cancelled browse changes nothing |
| test_move_back_and_forth_and_reset | Files move between Available and Selected; Reset returns them; Analyze is enabled only with files selected |
| test_analyze_reports_sets_and_writes_workbook | Identical category sets are reported once; the workbook lists each dataset folder with its ID and label pairs |
| test_analyze_errors | Analyzing with nothing selected, or a file that cannot be read, is reported |
| test_workbook_that_cannot_be_written_is_reported | A workbook that cannot be written (open in Excel) is reported instead of crashing |

## test_annotator_label.py

Tests `AnnotatorLabel.py`: the image label used to draw annotations. Mapping the mouse to image pixels, the box, click polygon and drag outline modes, shapes too small to keep, the label given to every shape, painting, and the image kept at its own resolution while the label is resized.

| Test | What it checks |
| --- | --- |
| test_simplify_path | A drag path keeps every fifth point; too short a path gives none |
| test_mouse_mapped_to_image_pixels | Mouse positions map to image pixels in a letterboxed label, clamped to the image |
| test_box | A dragged box becomes a shape with its four corners and the shape's label |
| test_box_from_the_image_corner | A box can start at the image's top-left pixel |
| test_a_click_is_not_a_box | A click without a drag makes no box |
| test_click_polygon | Clicked points become a polygon on right-click |
| test_click_polygon_needs_three_points | Fewer than three clicked points make no polygon |
| test_drag_outline | A dragged outline becomes a shape of every fifth point |
| test_short_drag_is_dropped | A short drag makes no shape |
| test_moves_and_releases_without_drawing | Moves and releases with nothing being drawn change nothing |
| test_default_shape_label | Without a label, shapes are labeled unknown |
| test_painting | The box preview, the finished box and the box kept on the image are painted |
| test_only_drag_outlines_are_filled | Only drag outlines are filled; boxes drawn after them are not |
| test_click_shapes_and_points_painted | Clicked points in progress are red; the finished polygon is green |
| test_short_drag_shape_painted | A two-point drag shape is drawn as lines |
| test_resize_keeps_the_image_resolution | Resizing the label rescales the view and keeps the image at its own size |

## test_api_key_dialog.py

Tests `dialogs/api_keys/APIKeyDialog.py`: the API Key Manager dialog. Loading the saved NEON token, USGS key and endpoints, showing and hiding a key, loading a key from a file, the endpoint Reset buttons, verifying keys in the background and the colored results log (copy and clear), and saving. The key checks are stand-ins; nothing is sent over the network.

| Test | What it checks |
| --- | --- |
| test_opens_with_saved_keys | Saved keys and endpoints fill the dialog; keys are hidden |
| test_opens_without_keys | With nothing saved the key fields are empty |
| test_show_hide_and_browse | The eye button shows and hides a key; Browse loads a key from a file and reports a file that cannot be read |
| test_endpoint_reset_buttons | Reset puts back the NEON and NIMS endpoints |
| test_verify_neon | Verify with no token says so; with a token the check runs in the background and its lines are logged |
| test_verify_usgs_without_key | USGS can be verified without a key; text such as < and & is shown as written |
| test_copy_and_clear_results | Copy puts the results on the clipboard; Clear empties them |
| test_save | Save stores the keys, with the default endpoint for an empty one |
| test_save_without_neon_token_asks | Saving without a NEON token asks first; No keeps the dialog open |

## test_api_key_manager.py

Tests `dialogs/api_keys/api_key_manager.py`: NEON and USGS key storage, defaults, saving, clearing and command-line overrides, in a temporary GRIME-AI settings folder.

| Test | What it checks |
| --- | --- |
| test_defaults | No keys and the default endpoints; nothing written until a save |
| test_save_and_reload | Saved keys and endpoints read back, trimmed |
| test_save_leaves_unspecified_values_unchanged | Saving one value leaves the others |
| test_blank_values_read_as_unset | Blank values read as not set |
| test_clear | Clearing removes the chosen keys and keeps the endpoints |
| test_cli_overrides_are_not_saved | Command-line keys apply to the session only |
| test_cli_raw_value_wins_over_file | A key given directly wins over a key file |
| test_cli_missing_key_file | A missing key file is reported and ignored |
| test_settings_folder_fallback | Keys are stored in the GRIME-AI Settings folder |

## test_api_key_verifier.py

Tests `dialogs/api_keys/api_key_verifier.py`: NEON token and USGS key checks, request headers, result lines and rate-limit notes. HTTP requests are replaced by recorded responses; no network access.

| Test | What it checks |
| --- | --- |
| test_mask_never_shows_the_key | A key is never shown, only masked |
| test_rate_note | The rate-limit note states the multiple over anonymous use |
| test_neon_without_token_sends_nothing | No request is sent without a NEON token |
| test_neon_accepted | An accepted token gives OK with rate limit, remaining and reset, and the token is not shown |
| test_neon_custom_endpoint | A custom NEON endpoint is used |
| test_neon_rejected_shows_detail | A rejected token gives FAIL with the server's message |
| test_neon_unexpected_status_and_missing_rate_headers | Other HTTP codes give UNEXPECTED; missing rate headers show Not available |
| test_neon_request_errors | Network errors, timeouts and other errors give FAIL with a reason |
| test_usgs_uses_current_water_data_api | The USGS check uses the current Water Data API |
| test_usgs_key_accepted | An accepted USGS key gives OK with the API version |
| test_usgs_anonymous | A missing or blank key is an anonymous request, reported as anonymous |
| test_usgs_failures_show_detail | Rejected and unexpected responses give FAIL with the first 120 characters of the message |
| test_usgs_network_error | A network error gives FAIL |

## test_app_qlabel.py

Tests `App_QLabel.py`: the main image label. Color segmentation regions (rectangles, polygons, free-form outlines), mask polygons (kept when added, filled in the chosen color), the composite slice (moved, resized, clamped to the image, converted to image columns), the hover text, and painting in each mode.

| Test | What it checks |
| --- | --- |
| test_rectangle_region | A dragged rectangle is drawn and kept; clearing removes it |
| test_release_without_a_region | A release with nothing drawn keeps nothing |
| test_polygon_region | Clicked points become a polygon on right-click and stay drawn |
| test_polygon_closed_by_double_click | A double-click closes a polygon of three or more points |
| test_polygon_with_two_points_is_dropped | Two points make no polygon |
| test_freeform_region | A traced outline is kept when the mouse is released |
| test_switching_shape_drops_a_half_drawn_one | Switching shape drops a half-drawn one |
| test_regions_from_saved_rois | Saved ROIs are drawn as rectangles and polygons |
| test_mask_polygons_are_kept_when_added | Each mask polygon is kept when added; the next one starts empty |
| test_mask_polygons_filled_in_the_chosen_color | Mask polygons are filled in the chosen color when fill is on |
| test_reset_mask | Reset drops the mask polygon being drawn |
| test_slice_settings_clamped_to_the_image | The slice center and width are kept on the image |
| test_slice_without_an_image | Without an image the slice values are kept as given |
| test_slice_in_image_columns | The slice is converted to image columns |
| test_slice_moved_by_dragging | Dragging moves the slice, stopping at the image edge |
| test_slice_resized_with_the_right_button | Right-dragging an edge resizes the slice, as wide as the image allows around its center |
| test_press_away_from_the_slice | A drag away from the slice draws a rectangle instead |
| test_slice_painted | The slice center and edges are painted |
| test_resize_keeps_the_slice_place | Resizing keeps the slice at the same place in the image |
| test_hover_text | Hover text comes from the text function; its errors are shown as text |
| test_nothing_drawn_when_off | Nothing is drawn with drawing off; saved rectangles are drawn in other modes |

## test_app_utils.py

Tests `App_Utils.py`: image helpers, file lists, GRIME AI folder setup, URL checks and date ranges. Runs in a temporary GRIME-AI folder with no network access.

| Test | What it checks |
| --- | --- |
| test_resize_with_aspect_ratio | Images resize to a given width or height, keeping the aspect ratio |
| test_convert_qimage_to_mat_shape | A QImage converts to a height x width x 3 array |
| test_convert_qimage_to_mat | A QImage converts to an array in RGB order |
| test_show_image_window_reuses_window_by_title | Gray, RGB, RGBA, float and 16-bit images show in one window per title |
| test_separate_and_sum_channels | Color channels are split into float arrays and summed |
| test_get_max_num_color_clusters | The largest color-cluster count across ROIs is found |
| test_draw_grid_vertical_lines | Vertical grid lines are drawn every 100 pixels |
| test_draw_grid_horizontal_lines_span_width | Horizontal grid lines are drawn every 100 pixels across the full width, on wide and tall images |
| test_get_image_count | Images are counted by extension, in one folder or with subfolders |
| test_get_file_list | File lists are sorted, optionally include subfolders, and are saved to sorted_list.txt |
| test_get_file_list_default_extension | The default extension finds JPG files only |
| test_get_file_list_single_extension_as_text | One extension given as text ("jpg", ".jpg" or "JPG") finds JPG files only |
| test_fetch_downloads_folder_path | The Downloads folder is found and created |
| test_create_grime_folders | Every GRIME AI folder is created and the image and root folders are saved in the app config |
| test_create_grime_folders_keeps_existing_settings | Folder settings the user already changed are kept |
| test_check_url_validity | A reachable URL gives 0; repeated HTTP or connection errors give -1 after 3 tries |
| test_get_range_of_dates | Every month from start to end is listed |

## test_cli_segment.py

Tests `cli_segment.py`: arguments, input checks, category checks and the SAM2 and SegFormer loops. The models are replaced by small stand-ins with known output, so no checkpoints are needed.

| Test | What it checks |
| --- | --- |
| test_parse_args | Command-line options and their defaults are read |
| test_parse_args_rejects_unknown_mode | An unknown model type is rejected |
| test_collect_single_image | A single image is found |
| test_collect_folder_sorted_and_filtered | A folder gives its images in order and skips other files |
| test_collect_errors | Both or neither of --image and --folder, or a missing image or folder, stops with a message |
| test_collect_empty_folder | A folder with no images stops with a message |
| test_validate_inputs | A missing model stops with a message; the output folder is created |
| test_validate_sam2_category_errors | A category not in the checkpoint, with no centroid data, or not a number stops with a message |
| test_validate_sam2_category_lists_available_ids | The message names the trained category and the IDs available |
| test_validate_sam2_category_ok | A trained category passes |
| test_run_segformer_outputs | SegFormer writes the mask, probability map, overlay and copy at the image's size |
| test_run_segformer_skips_mask_copy_and_prob | --no-mask, --no-copy and no probability maps are honored |
| test_run_sam2_saves_each_image | SAM2 saves every image with its score and probability map at the image's size |
| test_run_sam2_skips_images_without_a_mask | An image with no mask is skipped with a warning |
| test_run_sam2_without_logits_uses_score | With no probability map from the model, the score is used instead of NaN |
| test_run_sam2_model_load_failure | A model that fails to load stops with a message |
| test_main_runs_segformer | The full command runs and reports what it did |

## test_clustering.py

Tests `Clustering.py`: shared HSV color clustering of masked pixels, checked against ROI_Analyzer.

| Test | What it checks |
| --- | --- |
| test_cluster_masked_pixels | K-means, GMM and mean-shift label every masked pixel, find the right shares and colors, and mark pixels outside the mask -1 |
| test_cluster_empty_mask | An empty mask gives no clusters and every pixel labeled -1 |
| test_fewer_pixels_than_clusters_gives_one_cluster | Fewer masked pixels than clusters gives one cluster |
| test_meanshift_subsamples_large_masks | Mean-shift on a subsample still labels every masked pixel |
| test_matches_roi_analyzer | Shares and colors equal ROI_Analyzer's for each method |
| test_cluster_result_slots | ClusterResult accepts no extra attributes |

## test_coco_generation.py

Tests `dialogs/ML_image_processing/coco_generation.py`: the COCO 1.0 Generator tab. When Generate is enabled, the Browse buttons, writing instances_default.json from image and mask pairs or from one shared mask, the warning when nothing was found, errors, and Close.

| Test | What it checks |
| --- | --- |
| test_generate_enabled_with_folder_alone | Generate is enabled with only a folder when Use Single Mask File is unchecked |
| test_single_mask_needs_a_mask_file | With Use Single Mask File checked, Generate also needs a mask file; toggling the checkbox updates the button |
| test_mask_field_follows_checkbox | The mask file field and its Browse button follow the checkbox |
| test_browse_buttons | Browse fills the folder and mask fields; a cancelled Browse changes nothing |
| test_missing_inputs_warn | A missing folder or mask file is warned about |
| test_image_and_mask_pairs | name.jpg with name_mask.jpg pairs are written to instances_default.json; the message names the file |
| test_one_shared_mask | One shared mask is applied to every image in the folder |
| test_nothing_found_warns | No pairs found gives a warning and no file (an older file is left as it was) |
| test_shared_mask_without_images_warns | A shared mask with no images gives a warning |
| test_failure_is_reported | A mask that cannot be read is reported |
| test_close_standalone_rejects | Close closes the dialog when it stands alone |
| test_close_in_a_tab_closes_the_window | Close closes the ML dialog when the generator is shown as a tab |

## test_coco_generator.py

Tests `coco_generator.py` (CocoGenerator): COCO annotation generation from image and mask pairs.

| Test | What it checks |
| --- | --- |
| test_extract_annotations_square | A square mask produces the expected annotation |
| test_annotation_ids_are_sequential | Annotation IDs are numbered in sequence |
| test_generate_instances_json_from_pairs | An instances JSON file is written from image and mask pairs |
| test_no_pairs_writes_nothing | No file is written when there are no pairs |

## test_coco_segmentation_datasets.py

Tests `ml_core/coco_segmentation_datasets.py`: path helpers, image loading, mask building and the PyTorch datasets. Skipped when torch is not installed.

| Test | What it checks |
| --- | --- |
| test_normalize_path | Nested path lists flatten to a list of strings; empty lists and non-strings are rejected |
| test_to_string_path | Nested lists and tuples unwrap to the first string; bad input is rejected |
| test_to_path_list | A string or nested lists become a flat list of strings; bad items are rejected |
| test_load_image_returns_rgb | Images load in RGB order at full size |
| test_load_image_missing_raises | A missing image raises FileNotFoundError |
| test_build_mask_real_sample_equals_union | The category mask is the union of its real polygon annotations |
| test_build_mask_rle_forms | Compressed and uncompressed RLE annotations decode to the right mask |
| test_maybe_augment_only_for_enabled_training | Augmentation is skipped without a config, when disabled, and for validation |
| test_coco_water_dataset_item | An item is a 3 x size x size float image and a size x size 0/1 mask |
| test_coco_water_dataset_unknown_category | An unknown category raises ValueError |
| test_coco_water_dataset_split_is_disjoint_and_complete | Training and validation images do not overlap, cover every image and repeat run to run |
| test_multi_coco_dataset | Images from several folder and annotation pairs are combined |
| test_multi_coco_dataset_errors | Mismatched folder and annotation counts, or an unknown category, raise errors |

## test_coco_utils.py

Tests `COCO_Utils.py`: COCO JSON validation and cleaning, label counts, mask extraction and the dataset analysis report, using real sevmveblack PhenoCam annotations.

| Test | What it checks |
| --- | --- |
| test_load_coco_finds_single_json | The single JSON file in a folder is found and loaded |
| test_find_json_file_exits_on_none_or_several | No JSON file, or more than one, stops with an error |
| test_find_json_file_exits_on_missing_folder | A missing folder stops with an error |
| test_load_json_exits_without_images_section | A JSON file without an images section stops with an error |
| test_check_images_splits_present_and_missing | Images listed in the JSON are split into present and missing on disk |
| test_clean_data_drops_annotations_of_missing_images | Annotations of missing images are removed; categories are kept |
| test_process_all_present_changes_nothing | With every image present, the JSON is left alone and no backup is made |
| test_process_backs_up_and_cleans | With an image missing, the original is saved as .ORIGINAL and a cleaned JSON is written |
| test_get_image_label_counts_real_sample | Annotation counts per image and label match the real file, including labels with 0 |
| test_write_image_label_counts_to_xlsx | The Excel file has an Image column, sorted label columns and one row per image |
| test_write_image_label_counts_requires_loaded_data | Writing counts before loading raises RuntimeError |
| test_analyze_dataset_size | Fewer images than the minimum is reported |
| test_analyze_label_distribution | No labels, class imbalance and labels with too few examples are reported |
| test_analyze_coverage | Empty masks and masks under the coverage threshold are reported |
| test_analyze_annotation_density | Images with too few labels are reported |
| test_analyze_resolution_consistency | An image far from the average resolution is reported |
| test_analyze_mask_alignment | Missing masks and masks of the wrong size are reported |
| test_analyze_file_integrity | Unreadable images are reported |
| test_report_analysis_writes_report | The analysis report file lists the issues found |
| test_generate_colors_bgr_hues | Distinct colors are produced in BGR order |
| test_create_overlay_and_panel | The overlay blends the mask and the panel is a 2 x 2 grid |
| test_extract_masks_real_sample | Masks match the real annotations; color masks, overlays, panels, label counts and reports are written |
| test_extract_masks_skips_unreadable_image | An unreadable image is skipped and the rest are processed |
| test_extract_masks_coverage_of_one_square | Coverage of a single 10 x 10 square on a 20 x 20 image is 25% |
| test_extract_masks_coverage_counts_overlap_once | Overlapping annotations are counted once in coverage |

## test_color.py

Tests `Color.py`: image loading, K-means color quantization, dominant HSV colors, color bars and color segmentation.

| Test | What it checks |
| --- | --- |
| test_load_color_image_returns_rgb | Images load in RGB order |
| test_load_color_image_missing_returns_empty | A missing image returns an empty list |
| test_kmeans_two_colors | K-means finds both colors and their shares |
| test_centroid_histogram | Cluster shares sum to 1 in label order |
| test_centroid_histogram_with_empty_cluster | An empty cluster gets a share of 0 and the others keep theirs |
| test_extract_dominant_hsv_sorted_by_share | Dominant HSV colors are sorted by share |
| test_extract_dominant_hsv_from_polygon_pixel_list | A freeform ROI given as a pixel list is clustered |
| test_extract_dominant_hsv_returns_requested_count | The requested number of colors is returned |
| test_create_color_bar_fills_width_in_proportion | The color bar fills its width in proportion to the shares |
| test_plot_colors_fills_whole_bar | plot_colors fills the whole bar |
| test_segment_colors_keeps_matching_hue | Pixels matching an ROI's hue are kept and the rest are black |
| test_segment_colors_combines_rois | Matches from several ROIs are combined |
| test_segment_colors_red | Red hues near 0 are matched |
| test_segment_colors_hue_wraps_around | Hues match across the 179 to 0 wrap, within 8 below and 15 above a cluster |
| test_segment_colors_limits_are_parameters | The hue and saturation limits can be passed in |

## test_color_seg_feature_export.py

Tests `dialogs/color_segmentation/color_seg_feature_export.py`: per-image masks, masked texture, column layout, CSV rows and the XLSX workbook, on synthetic images whose answers are known.

| Test | What it checks |
| --- | --- |
| test_load_image_mask_binary | A binary mask file marks every non-zero pixel as inside |
| test_load_image_mask_class_index | A class-index mask marks only pixels equal to the chosen class |
| test_load_image_mask_color_file_is_converted_to_gray | A color mask file is converted to gray before use |
| test_load_image_mask_reasons | A missing, wrong-size or empty mask gives no mask and a reason |
| test_erode_shrinks_by_kernel_and_treats_border_as_outside | Erosion removes the filter footprint and treats the image edge as outside |
| test_masked_glcm_contrast_matches_unmasked_glcm | With a full mask, GLCM contrast equals the unmasked GLCM contrast |
| test_masked_glcm_contrast_of_checkerboard | A checkerboard gives GLCM contrast 255²/2 |
| test_masked_glcm_ignores_pixels_outside_mask | Noise outside the mask does not change GLCM contrast |
| test_masked_texture_with_too_few_samples_is_none | Every texture method gives no value when too few pixels are inside |
| test_masked_lbp_entropy_of_flat_region_is_zero | A flat region has LBP entropy 0 |
| test_masked_wavelet_detail_var_of_flat_region_is_zero | A flat region has wavelet detail variance 0 |
| test_block_all_marks_only_fully_inside_blocks | Wavelet blocks count only when every pixel is inside |
| test_largest_inside_rect_matches_brute_force | The largest rectangle inside a mask matches a brute-force search |
| test_largest_inside_rect_of_full_mask_is_whole_image | A full mask gives the whole image |
| test_compute_texture_scalars_order_and_selection | Only the selected texture methods are computed, in a fixed order |
| test_compute_texture_scalars_all_methods_on_flat_image | All texture methods run, and a flat image gives 0 |
| test_compute_texture_scalars_too_small_writes_placeholder | An image too small for texture gives -999 for every method |
| test_compute_texture_scalars_downsamples_large_images | Images are reduced to at most 512 pixels on the long side before texture |
| test_entropy_of_flat_image_is_zero | A flat image has entropy 0 |
| test_entropy_of_two_equal_levels_is_one_bit | Two equally common gray levels give 1 bit |
| test_entropy_counts_white_pixels | Pixels at 255 are counted in the entropy |
| test_entropy_accepts_inside_pixel_strip | Entropy works on the inside-pixel strip used for polygon ROIs |
| test_create_hyperlink_is_one_quoted_csv_field | The image hyperlink is one quoted CSV field |
| test_create_hyperlink_with_comma_in_path | A hyperlink to a path with a comma reads back as one CSV field |
| test_region_layout_whole_image_columns | Whole-image columns and their order |
| test_region_layout_roi_columns_are_prefixed_and_split_by_sheet | ROI columns carry the ROI name and go to the right XLSX sheet |
| test_region_layout_mask_adds_area_columns | A per-image mask adds area columns |
| test_texture_columns_need_the_texture_flag | Texture columns appear only when Texture is selected |
| test_layout_order_whole_rois_then_mask | Columns run whole image, then each ROI, then the mask |
| test_csv_line_inserts_blank_column_between_groups | A blank CSV column separates regions |
| test_fmt | Values are written with the right number of decimals; -999 stays an integer |
| test_flags_from_params | Feature switches are read from the color segmentation settings |
| test_roi_specs_from_roi_objects | Rectangle and polygon ROIs become plain data for worker processes |
| test_roi_values_use_only_pixels_inside_the_roi | Each ROI's greenness and intensity use only its own pixels |
| test_polygon_roi_excludes_bounding_box_corners | A polygon ROI ignores pixels in its bounding box but outside the polygon |
| test_hsv_hue_is_reported_in_degrees | Dominant hue is reported in degrees (green near 120) |
| test_uniform_region_with_more_clusters_than_colors | Extra color clusters on a uniform region get -999 and coverage 0 |
| test_roi_outside_image_gets_no_values | An ROI outside the image, or with no area, gets no values |
| test_roi_smaller_than_clustering_needs_gets_no_values | An ROI too small for color clustering gets no values |
| test_header_and_row_have_the_same_columns | The CSV header and each data row have the same columns |
| test_feature_row_mask_region | Mask features include area, area fraction and greenness inside the mask |
| test_feature_row_missing_mask_writes_placeholders | A missing mask writes -999 in every mask column |
| test_compute_image_row_missing_file | A missing image gives no row |
| test_compute_image_row_bad_image_does_not_raise | An unreadable image gives no row instead of stopping the export |
| test_write_feature_xlsx_sheets_and_separators | The XLSX has the right sheets, hyperlinks, values and gray separator columns |
| test_write_feature_xlsx_with_no_records | No XLSX is written when there are no rows |
| test_extract_roi_features_writes_csv_and_xlsx_in_order | A folder export writes the CSV and XLSX in image order and skips missing images |
| test_extract_features_with_nothing_selected_returns_early | Nothing is written when neither Whole Image nor an ROI is selected |
| test_training_data_filenames_share_a_stem | The CSV and XLSX share one TrainingData_ file name |
| test_extract_texture_and_save_file_option | The texture workbook and Fourier plot file are written |
| test_extract_texture_and_save_closes_its_figure | Each plot is closed after it is saved |
| test_extract_texture_and_save_embed_leaves_no_temp_file | An embedded plot leaves no temporary file behind |

## test_color_seg_roi_coco_export.py

Tests `dialogs/color_segmentation/color_seg_roi_coco_export.py`: Color Segmentation ROIs to COCO 1.0 and back, with categories, polygons, boxes, areas, one copy of every ROI per image, and reading ROIs from ROI_Masks and other COCO files.

| Test | What it checks |
| --- | --- |
| test_rectangle_becomes_four_corners | A rectangle ROI becomes its four corners |
| test_polygon_and_freeform_use_their_vertices | Polygon and freeform ROIs keep their points |
| test_polygon_without_points_falls_back_to_the_rectangle | A polygon with too few points uses its rectangle |
| test_bbox_and_area | Boxes and true polygon areas, in either winding |
| test_as_path | Image entries can be paths or image objects |
| test_export_replicates_every_roi_on_every_image | Every ROI is written for every image; same-named ROIs share a category; missing images get size 0 |
| test_export_default_filename | The default file name is ROI_Masks_ with a timestamp |
| test_unnamed_roi_is_called_roi | An unnamed ROI is called roi |
| test_export_errors | No ROIs or no images is an error |
| test_round_trip | Exported ROIs read back with their names, shapes, points and boxes |
| test_other_coco_files | Other COCO files: longest polygon kept, flat polygons and boxes read, RLE skipped |
| test_load_errors | A file with no images or no usable ROIs is an error |

## test_color_seg_roi_data.py

Tests `dialogs/color_segmentation/color_seg_roi_data.py`: one color-segmentation ROI. Its stored values, scaling a rectangle or polygon drawn on screen to image pixels, and the pixels inside it.

| Test | What it checks |
| --- | --- |
| test_stored_values | Every stored value reads back |
| test_screen_roi_scaled_to_image | A screen rectangle and polygon are scaled to image pixels |
| test_extract_rectangle | The rectangle's pixels are cut out |
| test_rectangle_pixels | A rectangle's patch, mask and inside pixels |
| test_polygon_pixels | A polygon's patch, mask and inside pixels |
| test_polygon_with_too_few_points_uses_the_rectangle | A polygon of fewer than three points uses the rectangle |
| test_clipped_at_the_image_edge | Rectangles and polygons are clipped at the image edge |
| test_outside_or_empty | A region outside the image or empty has no pixels |

## test_color_segmentation_dlg.py

Tests `dialogs/color_segmentation/ColorSegmentationDlg.py`: the Color Segmentation dialog. Add ROI, the ROI shape buttons, Build Feature File enabled only with a region selected, the texture options, the signals of the other buttons, the developer-only test button, each dialog keeping its own ROI parameters, and the control states saved on close and restored next time. Theme changes are not followed.

| Test | What it checks |
| --- | --- |
| test_add_roi_sends_name_clusters_and_shape | Add ROI sends the name, cluster count and shape |
| test_each_dialog_has_its_own_roi_parameters | Each dialog keeps its own ROI parameters; one dialog's values do not carry into another |
| test_shape_buttons | Each shape button sends its shape once |
| test_build_needs_a_region | Build Feature File needs Whole Image or ROI checked; the tooltip says so |
| test_texture_options | The texture options and whether texture is used |
| test_buttons_send_their_signals | Delete all, Build, Export, Import, the greenness boxes and Close send their signals |
| test_cluster_change_refreshes_rois | Changing the cluster count refreshes the ROIs; the cluster box can be disabled |
| test_test_button_hidden_for_other_users | The test button is hidden for other users |
| test_test_button_for_developers | The test button works for the developers |
| test_settings_saved_on_close_and_restored | Clusters, shape, texture and index choices are saved on close and restored next time |
| test_every_control_but_the_roi_name_is_saved | HSV, Display ROIs, Calc Colors and both region boxes are saved and restored; the ROI name is not |
| test_bad_saved_values_are_skipped | A saved value that cannot be used is skipped |
| test_settings_unavailable | Without the settings file the dialog opens with its defaults |
| test_save_skips_a_failing_entry | A setting that cannot be saved does not stop the others |

## test_composite_slice_dlg.py

Tests `dialogs/composite_slice/CompositeSliceDlg.py`: the Composite Slice dialog. Loading an image, the slider and width box moving the slice, the controls following the slice when the dialog is resized, the extracted-slice popup, Generate and Cancel.

| Test | What it checks |
| --- | --- |
| test_initial_values_from_the_form | The slice starts from the slider and width values in the form |
| test_load_image | Loading an image shows it and sets the slider and width ranges |
| test_missing_image_is_ignored | An image that cannot be read is ignored |
| test_slider_and_width_move_the_slice | The slider and width box move and size the slice; the position field follows |
| test_controls_follow_the_slice_after_a_resize | After a resize the image keeps its shape and the slider, width and position follow the slice |
| test_resize_before_an_image_keeps_the_form_ranges | Resizing before an image is loaded keeps the form's ranges |
| test_extracted_slice_popup | The extracted slice is shown at full size; no image or an empty slice shows nothing |
| test_generate_and_cancel | Generate and Cancel send their signals; Cancel closes the dialog |
| test_edge_helpers | The center and edge hit checks |
| test_slice_stays_on_the_same_image_columns_after_a_resize | Resizing the dialog keeps the slice on the same image columns |

## test_composite_slices.py

Tests `CompositeSlices.py`: one strip per image placed side by side, split into several files when the composite would exceed the JPEG width limit. Images are synthetic, each a single known gray level.

| Test | What it checks |
| --- | --- |
| test_crop_takes_exactly_the_rectangle | Each strip is exactly the chosen rectangle |
| test_composite_places_one_full_strip_per_image | Strips are placed side by side in image order with no gaps |
| test_widths_split_at_the_jpeg_limit | Wide composites split under the JPEG limit with every strip accounted for |
| test_narrow_composite_is_one_image | A narrow composite is one image |
| test_equal_split_option | The equal-split option divides the width evenly |
| test_split_composite_keeps_every_strip_in_order | Split composites keep every strip, in order, including the shorter last file |

## test_convergence_analysis.py

Tests `ml_core/convergence_analysis.py`: trend fitting, noise, meaningful-improvement projection and early-stopping bookkeeping, on loss curves built from known formulas.

| Test | What it checks |
| --- | --- |
| test_min_epochs_from_term_count | Minimum epochs follow from each trend's term count (5 for a line, 6 for a decaying curve) |
| test_aicc_formula | AICc matches its formula and stays finite for a perfect fit |
| test_too_few_epochs | Fewer than 5 epochs gives no trend and enough_epochs = False |
| test_five_epochs_fit_line_only | Five epochs fit a straight line only |
| test_decaying_curve_selected_and_recovered | A decaying loss is fitted as a decaying curve with the right plateau, drop and rate |
| test_straight_line_selected_and_recovered | A straight-line loss is fitted as a line with the right intercept, slope and noise |
| test_noise_is_residual_standard_error | Noise is the residual standard error of the trend |
| test_rising_loss_is_not_decreasing | A rising loss is reported as not decreasing |
| test_line_projection_is_smallest_epoch_count_beyond_threshold | For a line, the projected epochs are the fewest whose decrease exceeds k x noise |
| test_decay_projection_and_level_off | For a decaying curve, the projected epochs to the next meaningful gain and to level-off are correct |
| test_levelled_off_curve | A curve with little decrease left is reported as levelled off |
| test_zero_sigma_threshold_on_decaying_curve | A threshold of 0 sigmas gives a projection instead of an error |
| test_tracker_any_decrease_counts_before_trend | Before a trend can be fitted, any decrease counts as an improvement |
| test_tracker_requires_meaningful_drop_once_trend_exists | Once a trend exists, only a decrease larger than k x noise counts |

## test_datasetutils.py

Tests `utils/datasetutils.py`: category lookup, mask decoding, dataset loading, the annotation index, ground-truth masks and train/validation splitting, using real sevmveblack PhenoCam annotations.

| Test | What it checks |
| --- | --- |
| test_get_category_id | Category names are found ignoring case and surrounding spaces |
| test_get_category_id_unknown_lists_available | An unknown label raises ValueError listing the available names |
| test_seg_to_mask_polygon | A polygon decodes to a 0/1 mask of the right area |
| test_seg_to_mask_uncompressed_and_compressed_rle | Uncompressed and compressed RLE decode to the right mask |
| test_rasterize_polygon_rle_keeps_holes | An RLE ring keeps its hole |
| test_load_images_and_annotations_real_sample | Images on disk and in the JSON are loaded with their annotations |
| test_load_images_skips_unlisted_unannotated_and_non_jpeg | Images not in the JSON, without annotations, missing from disk, or not JPEG are skipped |
| test_load_images_unknown_label_raises | An unknown target label raises ValueError |
| test_load_images_missing_folder_or_file_raises | A missing folder or annotation file raises OSError |
| test_annotation_index_keeps_same_names_in_two_folders_apart | Files with the same name in two folders stay separate in the index |
| test_load_true_mask_binary_target | The binary mask for a target category equals the union of its annotations |
| test_load_true_mask_binary_target_absent | A target category not in the image gives an empty mask and found = False |
| test_load_true_mask_categorical | The categorical mask holds each pixel's category ID |
| test_load_true_mask_errors | An unknown mode or an image not in the index raises ValueError |
| test_load_true_mask_no_annotations_returns_empty | An image with no annotations gives an empty mask |
| test_load_all_true_masks_categories | A mask is returned for every category in the image |
| test_load_all_true_masks_single_annotation_category | A category with one annotation gets that annotation's mask |
| test_load_all_true_masks_unions_annotations_of_a_category | A category with several annotations gets the union of all of them |
| test_get_annotations_for_image | An image's annotations are returned, or none for an unknown image |
| test_get_image_size | Image height and width are read; a missing image raises FileNotFoundError |
| test_split_dataset_sizes | Training and validation sizes follow the fractions, with held-out images when they sum under 1 |
| test_split_dataset_rejects_bad_fractions | Negative fractions or fractions summing over 1 raise ValueError |
| test_split_dataset_keeps_copies_together | Copies of an image in two folders always land in the same split |
| test_save_split_dataset | The split is saved as JSON, creating the folder if needed |

## test_device_utils.py

Tests `ml_core/device_utils.py`: device choice (CUDA, MPS, CPU), per-device helpers and platform information. CUDA and MPS are simulated. Skipped when torch is not installed.

| Test | What it checks |
| --- | --- |
| test_device_choice | CUDA, then MPS, then CPU is chosen, with the right GPU name |
| test_cuda_name_falls_back | An unreadable CUDA device name becomes "NVIDIA GPU" |
| test_mps_available_never_raises | A failing MPS check returns False |
| test_mps_fallback_env_set | The MPS CPU-fallback setting is on |
| test_type_of | Devices given as torch.device, int or text map to cuda, mps or cpu |
| test_type_of_none_uses_current_device | No device means the current device |
| test_amp_pin_memory_and_ultralytics | Mixed precision and pinned memory are CUDA only; Ultralytics gets 0, "mps" or "cpu" |
| test_cpu_helpers_do_nothing | Cache, synchronize and memory calls do nothing on CPU |
| test_cuda_helpers_call_cuda | Cache, synchronize and memory calls use CUDA on CUDA |
| test_helper_errors_are_swallowed | Errors in these calls are ignored |
| test_manual_seed_all_is_reproducible | The same seed gives the same random numbers |
| test_os_label_windows | Windows 11 is recognized from its build number, with the edition |
| test_os_label_mac_and_linux | macOS and Linux labels show version and machine |
| test_platform_info | Platform information has every key, in display order |
| test_platform_info_mps | Platform information reports MPS and the Apple GPU |

## test_edge_detection_dlg.py

Tests `dialogs/edge_detection/EdgeDetectionDlg.py`: the Edge Detection dialog. The settings sent on open, each edge and feature method, kernel sizes kept to 3, 5 or 7, the Canny kernel reaching the edge detector, the low threshold kept below the high one, changes sent only for the active method family, and the sent settings being copies. The main window is a stand-in.

| Test | What it checks |
| --- | --- |
| test_settings_sent_on_open | Opening sends Canny with thresholds 150/50 and kernels 3; ORB defaults to 500 features |
| test_canny_kernel_reaches_the_edge_detector | The Canny kernel size reaches the edge detector |
| test_edge_methods | Each edge method is sent and switches feature detection off |
| test_feature_methods | SIFT and ORB are sent and switch edge detection off |
| test_kernel_sizes_kept_legal | Kernel sizes are kept to 3, 5 or 7 |
| test_low_threshold_kept_below_high | The low threshold is kept below the high one |
| test_changes_sent_only_for_the_active_family | Edge settings are sent only while an edge method is selected, ORB settings only while a feature method is |
| test_sent_settings_are_copies | Changing the sent settings does not change the dialog's |
| test_each_dialog_has_its_own_settings | Each dialog keeps its own settings |
| test_cancel_closes | Cancel closes the dialog |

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

## test_export_coco_masks_dlg.py

Tests `dialogs/extract_coco_masks/ExportCOCOMasksDlg.py`: the Extract COCO Masks dialog. Listing every folder that holds an instances_default.json, Browse, OK going ahead only when such a folder was found, and Cancel.

| Test | What it checks |
| --- | --- |
| test_lists_folders_with_annotations | Every folder under the chosen one with an instances_default.json is listed |
| test_browse | Browse fills the folder; an empty folder is reported; a cancelled Browse changes nothing |
| test_ok_goes_ahead_with_found_folders | OK goes ahead when annotation folders were found |
| test_ok_without_a_folder | OK without a folder is reported and cancels |
| test_ok_with_no_annotation_folders_found | OK with no instances_default.json found is reported and cancels |
| test_ok_with_a_folder_that_does_not_exist | OK with a folder that does not exist is reported and cancels |
| test_cancel | Cancel sends cancel and closes the dialog |

## test_feature_bar_chart.py

Tests `utils/feature_bar_chart.py`: the small bar chart the ROI Analyzer shows for LBP and Fourier. Runs offscreen.

| Test | What it checks |
| --- | --- |
| test_linear_heights_are_fractions_of_the_largest | Bars are scaled to the largest value; missing, unreadable and negative values draw no bar |
| test_linear_heights_with_nothing_to_draw | No values, all zeros or all missing draw nothing |
| test_log_heights | On a log scale the smallest bar keeps a sliver and the largest is full height; equal values are full height |
| test_value_text_and_short_names | Values show with the set decimals or n/a; end labels drop the feature name |
| test_bar_index_at | The bar under the mouse is found; outside the bars there is none |
| test_tooltip_shows_name_and_value | Hovering a bar shows its name and value; leaving the bars hides the tooltip |
| test_paints | The chart draws linear, log, empty and all-zero values at its size, with bars in the bar color |
| test_size_and_options | Chart height and decimals are parameters |

## test_feature_extraction_options_dlg.py

Tests `dialogs/ML_image_processing/FeatureExtractionOptionsDlg.py`: loading the saved options, which fields are enabled for each method and texture, Restore Defaults, Help for the open tab, checking the Gabor frequencies, and saving with OK.

| Test | What it checks |
| --- | --- |
| test_loads_saved_options | Saved clustering, texture and output options fill the dialog, including a wavelet not in the list |
| test_mean_shift_fields | Mean-Shift enables Auto and the quantile or bandwidth field to match |
| test_texture_fields_follow_checkboxes | Each texture's fields are enabled only when it is checked |
| test_ok_saves_options | OK saves every option and closes the dialog |
| test_bad_gabor_frequencies_are_refused | Empty, non-numeric, zero or above 0.5 Gabor frequencies are refused and the Texture tab is shown |
| test_gabor_frequencies_with_semicolons | Frequencies separated by semicolons are accepted; unreadable ones are saved as none when Gabor is off |
| test_save_failure_is_reported | Options that cannot be saved are reported |
| test_restore_defaults_and_help | Restore Defaults resets the fields without saving; Help shows the open tab's text; Cancel rejects |

## test_fft_utils.py

Tests `utils/fft_utils.py`: FFT utilities used for blur triage and texture features, and blur calibration from Good and Blurry images.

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
| test_blur_scores_at | Blur scores from ring powers at a given cutoff; an image with no power scores 0 |
| test_choose_cutoff_finds_the_boundary_that_separates_blurry_images | The automatic cutoff is the ring boundary that best separates blurry images |
| test_choose_cutoff_with_no_spread_falls_back | Identical images fall back to the default cutoff |
| test_choose_cutoff_needs_a_2d_array | Wrongly shaped input falls back to the default cutoff |
| test_calibrate_blur_bounds_separated_sets | Labeled Good and Blurry sets give ordered bounds and a cutoff |
| test_calibrate_blur_bounds_overlap | Overlapping sets are reported as overlapping |
| test_calibrate_blur_bounds_without_spread_uses_the_gap | With no spread, the bounds are the medians |
| test_calibrate_blur_bounds_cannot_separate | Inseparable, empty or mismatched sets give no calibration |
| test_calibrated_threshold_with_overlap_uses_the_medians_midpoint | Overlap uses the midpoint of the two medians |
| test_calibrated_threshold_with_few_images_uses_the_bounds_midpoint | Too few images uses the midpoint of the bounds |
| test_calibrated_threshold_keeps_the_folder_threshold_within_the_bounds | The folder's own threshold is kept within the calibrated bounds |
| test_calibrated_threshold_with_identical_scores_uses_the_bounds_midpoint | Identical folder scores use the midpoint of the bounds |
| test_flag_blurry_without_spread_flags_nothing | Identical scores flag nothing |
| test_radial_profile_of_tiny_image_has_empty_rings | A tiny image gives empty rings as 0 |

## test_file_utilities_dlg.py

Tests `dialogs/file_utilities/FileUtilitiesDlg.py`: the File Utilities dialog. The image folder restored from and saved to the settings, a committed folder change sent to the main window, Browse, Fetch Image List, the video, GIF, composite slice and triage buttons, closing, and the image date range helper. The main window and video maker are stand-ins.

| Test | What it checks |
| --- | --- |
| test_folder_restored_from_settings | The saved image folder is shown on open |
| test_no_saved_folder | With no saved folder the field is empty |
| test_typing_saves_and_commit_is_sent | Typing saves the folder; finishing the edit sends it to the main window |
| test_browse | Browse sets, saves and sends the folder; a cancelled Browse changes nothing |
| test_fetch_with_a_folder | Fetch Image List sends the folder and the recursive choice |
| test_fetch_without_a_folder_asks_for_one | Fetch with no folder asks for one, then fetches it |
| test_fetch_cancelled_fetches_nothing | Fetch with no folder and a cancelled Browse fetches nothing |
| test_video_and_gif | Create Video and Create GIF use the image folder |
| test_slice_and_triage_signals | Composite slice and triage send their signals; the placeholder buttons do nothing |
| test_closing_saves_and_commits | Closing (OK or Cancel) saves the folder and sends it to the main window |
| test_parent_without_commit_handler | A parent without the commit handler is fine |
| test_local_file_dates | The first and last image dates come from the file names |

## test_gap_report.py

Tests `reporting/gap_report.py`: timestamp parsing, capture cadence, missing-image detection, time zones, and the HTML, CSV and PDF reports.

| Test | What it checks |
| --- | --- |
| test_parse_timestamp_formats | Each supported filename timestamp format parses |
| test_parse_timestamp_rejects_unrecognized_name | An unrecognized filename is rejected |
| test_resolve_usgs_tz | USGS time zones resolve correctly |
| test_analyze_finds_missing_slots | A missing hourly capture is found (12:00 on day 2 of 3) |
| test_analyze_reports_missing_day | A missing day is reported |
| test_analyze_absorbs_clock_jitter | Captures a few seconds off schedule still land in their slots |
| test_analyze_rejects_folder_without_timestamps | A folder with no timestamped files is rejected |
| test_continuous_capture_uses_the_whole_day | Round-the-clock captures use the whole day |
| test_capture_seconds_before_midnight_counts_as_the_next_days_midnight | A capture stamped seconds before midnight fills the next day's 00:00 |
| test_utc_captures_are_shown_in_the_site_time_zone | UTC captures are shown in the site's time zone |
| test_given_cadence_overrides_the_inferred_one | A given cadence replaces the inferred one |
| test_cadence_falls_back_to_15_minutes_for_one_image | One image falls back to a 15-minute cadence |
| test_folder_listing_only_counts_images | Only image files in a folder are counted |
| test_missing_source | A missing folder is an error |
| test_reports_folder | Reports go beside an Images folder, otherwise inside the folder |
| test_generate_gap_report_writes_html_csv_and_pdf | The HTML, CSV and PDF reports are written with the right numbers |
| test_report_marks_whole_missing_days | Fully missing days are counted and marked |
| test_html_escapes_the_source_name | The folder name is escaped in the HTML |
| test_pdf_report_pages_the_gap_table | Long gap tables continue on further PDF pages |
| test_pdf_failure_does_not_stop_the_report | A PDF failure still leaves the HTML and CSV |
| test_command_line | The command line writes the report; no arguments shows the usage |

## test_green_image_generator.py

Tests `GreenImageGenerator.py` against `vegetation_indices.py`: solid, splotch, mask and greenness edge-case test images and their expected values.

| Test | What it checks |
| --- | --- |
| test_every_case_is_generated | Every edge case produces an image |
| test_image_modes_and_sizes | Images have the expected color modes and sizes |
| test_expected_values_match_get_greenness | The spreadsheet's expected GCC, NDVI and RGI equal what GRIME AI computes |
| test_reference_color_detects_red_blue_swap | Reading the reference color in BGR order changes NDVI and RGI |
| test_expected_indices | Each case's indices equal the expected values |
| test_helpers | HSV to RGB and file-name timestamps |
| test_make_dirs | The output folders are created |
| test_flat_solids | Flat solid images and their spreadsheet values |
| test_textured_solids_report_measured_color | Textured solids report their measured color and spread |
| test_splotch_images | Splotch images on flat and textured backgrounds, with green splotches |
| test_mask_images | White and black masks in PNG, JPG and TIF |
| test_generate_all | Every image set is generated |

## test_holdout_evaluator.py

Tests `ml_core/holdout_evaluator.py`: holdout-season image selection, prompts, metrics, overlays, CSV and PDF report, and the full run against a checkpoint. The full run uses a stand-in for sam2, hydra and omegaconf whose predictions are set by each test. Skipped when torch is not installed.

| Test | What it checks |
| --- | --- |
| test_init_creates_output_folder | The Holdout_Validation folder is created |
| test_collect_eval_pairs | Only images from the holdout seasons with the target annotated are evaluated |
| test_build_centroid_prompt | The prompt is the centroid of the true mask; an empty mask gives none |
| test_compute_metrics_known_counts | Precision, recall, Dice, IoU and accuracy match known counts |
| test_compute_metrics_empty_prediction_and_truth | Empty prediction and truth give Dice 0 and accuracy 1 |
| test_aggregate | Metrics are averaged over images with the image count and seasons |
| test_save_overlay_colors | The overlay panel is side by side with true positives green, false positives red, false negatives cyan |
| test_save_csv | The CSV has one row per image plus an AGGREGATE row |
| test_save_report_pdf | The PDF report is written |
| test_run_requires_sam2 | Running without sam2 installed raises ImportError |
| test_run_end_to_end | A checkpoint is loaded, the model is built from the SAM 2.1 config, each holdout image is predicted from its centroid prompt, and the metrics, CSV, overlays, PDF and progress bar are produced |
| test_run_prediction_matches_truth | A prediction equal to the annotation gives Dice, IoU, precision and recall of 1; no overlays when turned off |
| test_run_unknown_category | A category not in the checkpoint raises an error listing the available ones |
| test_run_no_images_in_holdout_seasons | No annotated images in the holdout seasons gives no result and no files |
| test_run_cancelled | Closing the progress bar stops the run with no result and no files |
| test_run_skips_failed_images_and_finishes_progress | An unreadable image is skipped and the progress bar still reaches the end |
| test_run_with_no_usable_prediction_returns_none | Failed or empty predictions give no result and no CSV, and the progress bar reaches the end |
| test_run_skips_image_without_centroid | An image without a centroid prompt is skipped |

## test_http_client.py

Tests `http_client.py`: every request has a timeout, retries are bounded, and failures raise or report False. Requests are answered by a stand-in; no network access.

| Test | What it checks |
| --- | --- |
| test_every_request_gets_the_default_timeout | Requests without a timeout get the default |
| test_a_given_timeout_is_kept | A given timeout is used |
| test_session_retries_are_bounded | Retries are limited and only for server errors on GET and HEAD |
| test_get | GET passes its options and timeout |
| test_get_bytes_and_text | Image and page downloads return their content |
| test_http_errors_raise | HTTP errors raise |
| test_is_reachable | Reachable for answers below 500 |
| test_is_reachable_never_raises | A connection error gives False instead of raising |

## test_image_navigation_dlg.py

Tests `dialogs/image_navigation/ImageNavigationDlg.py`: the Image Navigation dialog. Filling the filmstrip without changing the image the main window shows, the image index set by the main window, the user's choice in the spin box or filmstrip sent once, Reset, and the selected-thumbnail border.

| Test | What it checks |
| --- | --- |
| test_nothing_sent_before_images | Nothing is sent before images are listed |
| test_filling_the_filmstrip | The filmstrip is filled and thumbnails load in batches; missing or unreadable files stay blank; nothing is sent |
| test_opening_at_the_current_image | Opening at the main window's image shows it in the spin box and filmstrip without sending it back |
| test_user_picks_in_the_filmstrip | Picking a thumbnail sends its index and updates the spin box |
| test_user_changes_the_spin_box | A spin box change is sent once |
| test_spin_box_entry_moves_the_filmstrip | Entering an index moves the filmstrip; an index out of range is ignored |
| test_reset | Reset sends image 1 and selects the first thumbnail |
| test_new_list_replaces_the_old | A new list replaces the old one and its thumbnails |
| test_selected_border | The selected thumbnail gets a border |
| test_cancel_closes | Cancel closes the dialog |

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

## test_image_organizer_dlg.py

Tests `dialogs/image_organizer/ImageOrganizerDlg.py`: the Image Organizer dialog. Fields saved and restored between sessions, choosing and scanning a folder in the background, a scan replaced by a newer one, the example filename, the seconds warning, the blue dots on fields that would change files, moving images without a date, running the organizer, Revert, and errors. The organizer functions and the progress wheel are stand-ins.

| Test | What it checks |
| --- | --- |
| test_opens_empty | With nothing saved the dialog opens empty, themed and sized to its fields |
| test_fields_saved_on_close_and_restored | Fields and options are saved on close and restored, and the folder is scanned again |
| test_restored_folder_that_no_longer_exists | A saved folder that is gone is shown but not scanned |
| test_settings_errors_are_logged | Settings that cannot be read or saved are logged |
| test_pick_and_scan | Choosing a folder sets the site name, scans in the background, counts images and gives the seconds heads-up |
| test_recursive_toggle_rescans_without_heads_up | Toggling Recursive scans again without the heads-up |
| test_scan_error | A scan error is reported and the counts reset |
| test_newer_scan_replaces_a_running_one | A newer scan keeps the running one alive until it ends, closes its wheel and ignores its result |
| test_seconds_warning | The seconds warning shows how many images share a minute, only with seconds off |
| test_seconds_warning_without_cache_or_images | The warning lists the folder itself when needed and hides on an error |
| test_change_dots | A blue dot marks Copyright, Title, Comments or Site Information when it would change a scanned file |
| test_site_info_grows_the_dialog | Long site information grows its field and the dialog |
| test_run_without_folder | Run without a folder is refused |
| test_run_moves_undated_images_and_organizes | Images without a date are moved first and logged; the organizer runs with the fields; the folder is scanned again |
| test_run_with_warnings_then_revert | Warnings are counted; Revert undoes the run from its log |
| test_revert_with_issues_or_error | Revert problems are listed (cut at 10); a Revert error is reported |
| test_run_error_and_move_failure | An organizer error is reported; a failed move is logged |
| test_progress_updates | Scan, run and Revert progress update their wheels |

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

## test_image_triage.py

Tests `ImageTriage.py` without the GUI: flagging, moving, the CSV/XLSX/JSON report and image alignment, on synthetic images whose answers are known. Runs in a temporary GRIME-AI folder.

| Test | What it checks |
| --- | --- |
| test_report_flags_dark_and_bright_images | Dark and bright images are marked Review; a good image is Nominal |
| test_xlsx_and_settings_sidecar | The XLSX results and settings sheets and the JSON settings file are written |
| test_flagged_images_are_moved | Flagged images are moved to MovedImages and the report shows where |
| test_no_report_and_nothing_flagged | With no report and nothing flagged, no files are written |
| test_recursive_search | Subfolders are searched only when asked |
| test_shift_of_translated_image | A 12-pixel shift is measured |
| test_alignment_of_rotated_image_leaves_input_unchanged | A 5-degree rotation is measured and the image is not drawn on |
| test_featureless_images_do_not_stop_alignment | Images with too few features give no shift or rotation instead of stopping the run |
| test_triage_with_alignment_writes_poly_and_warp | Alignment writes the feature-match and warped images and reports the rotation |

## test_lora_segmentation_losses.py

Tests `ml_core/lora_segmentation_losses.py`: Dice, Tversky, focal and Lovasz losses on small tensors with known answers. Skipped when torch is not installed.

| Test | What it checks |
| --- | --- |
| test_binary_dice_perfect_and_disjoint | Binary Dice loss is 0 for a perfect match and 1 for no overlap |
| test_binary_dice_known_overlap | Binary Dice loss matches a known overlap |
| test_multiclass_dice | Multi-class Dice loss is 0 for perfect and 1 for swapped classes |
| test_tversky_perfect_prediction | Tversky loss is 0 for a perfect prediction |
| test_tversky_alpha_beta_weight_errors | Alpha weights false positives and beta false negatives as in the formula |
| test_tversky_skips_background_for_multiclass | Multi-class Tversky averages over foreground classes only |
| test_focal_gamma_zero_is_cross_entropy | Focal loss with gamma 0 equals cross-entropy |
| test_focal_down_weights_easy_pixels | Focal loss matches its formula for an easy pixel |
| test_lovasz_perfect_prediction | Lovasz loss is 0 for a perfect prediction |
| test_lovasz_grad_of_empty_input | The Lovasz gradient of an empty input is empty |
| test_lovasz_completely_wrong_prediction_is_one | Lovasz loss is 1 for a completely wrong prediction |
| test_lovasz_batch_without_foreground | A batch with no foreground gives a loss of 0 instead of an error |

## test_lora_wrapper.py

Tests `ml_core/lora_wrapper.py`: wrapping a model with LoRA adapters, the LoRA-only optimizer, the saved LoRA settings, and saving and reloading adapters. The model is a small block with query, key, value and classifier layers, so no download is needed.

| Test | What it checks |
| --- | --- |
| test_defaults | Default rank, alpha, dropout and bias |
| test_to_dict_rebuilds_the_same_lora_config | The saved LoRA settings rebuild the same LoraConfig |
| test_apply_freezes_base_and_trains_adapters | Only the adapters and the classifier are trainable; the model still runs |
| test_apply_uses_detected_device | Without a device, the detected device is used |
| test_optimizer_covers_only_trainable_parameters | The AdamW optimizer holds only the trainable parameters, with the given learning rate and weight decay |
| test_training_step_changes_only_adapters | Training steps change the adapters and leave the base weights alone |
| test_calls_before_apply_raise | The optimizer and saving need a wrapped model first |
| test_save_and_load_adapters_round_trip | Saved adapters reload onto a fresh model with the same outputs |
| test_load_adapters_uses_detected_device | Reloading without a device uses the detected device |

## test_mask_editor_dlg.py

Tests `dialogs/mask_editor/MaskEditorDlg.py`: the Mask Editor dialog. Each drawing-color button sends its own color, the add, generate, reset, fill polygon and close signals, and the auto-save and fill settings.

| Test | What it checks |
| --- | --- |
| test_each_color_button_sends_its_color | Each color button sends its own color, which a brush paints solid |
| test_colors_are_all_different | The six colors are all different |
| test_buttons_send_their_signals | Add, Generate, Reset, Fill Polygon and Close send their signals |
| test_closing_sends_close | Closing the dialog sends close |
| test_settings | The auto-save and fill settings are read back |

## test_mask_viewer.py

Tests `dialogs/ML_image_processing/mask_viewer.py`: the COCO Viewer tab. Loading an annotation file (statistics, images without masks, polygon or RLE masks, missing image files), the filmstrip, one mask or all masks, the mask list, opacity and border options (saved and restored), stepping with the buttons and arrow keys, and category colors.

| Test | What it checks |
| --- | --- |
| test_load_statistics_and_first_image | Statistics, mask list, mask type and status are shown for the first image |
| test_missing_image_files_are_reported | Images listed in the file but not on disk are reported, the list cut at 10 |
| test_unreadable_or_empty_file | An unreadable file is reported; a file with no images says so and navigation does nothing |
| test_segmentation_types | Polygon only, RLE only and no segmentations are told apart |
| test_images_without_masks | Images with no annotation are listed |
| test_unreadable_image | An image that cannot be read is reported in the view |
| test_next_and_previous | Next and Previous step through masks, then images, and stop at the ends |
| test_next_mask_after_no_mask_shows_the_mask | After picking No mask, Next and Previous show a mask again |
| test_pick_mask_from_list_and_filmstrip | Picking a mask in the list or an image in the filmstrip shows it |
| test_arrow_and_space_keys | Left and Right step through masks; Space switches to all masks; other keys pass on |
| test_show_all_masks_with_border | All masks mode changes the button labels, enables the border options and outlines the picked mask |
| test_options_saved_and_redraw | Opacity, border width and border on or off are saved and the image is redrawn |
| test_options_restored_on_show | The last file and the mask options are restored when the tab is shown |
| test_choose_file | A file picked or typed is loaded and remembered; a missing file is ignored |
| test_filmstrip_thumbnails | Thumbnails load in batches; an unreadable image keeps an empty thumbnail |
| test_borders | Borders are drawn for nested and flat polygons and for compressed and uncompressed RLE |
| test_category_colors_leave_numpy_random_alone | Category colors are fixed per category and do not reseed numpy's random numbers |
| test_resize_redraws | Resizing redraws the image |

## test_mask_visualizer.py

Tests `dialogs/ML_image_processing/mask_visualizer.py`: decoding COCO polygons and RLE masks, mask centroids, and the overlay, border and corner-marker drawings, on masks whose centroid is known.

| Test | What it checks |
| --- | --- |
| test_default_colors_are_stable_per_category | Each category always gets the same color |
| test_polygons_from_seg | Single and multiple polygons are read the same way |
| test_decode_polygon_and_cache | Polygons decode to masks, cached on the annotation |
| test_decode_without_cache | With caching off, the annotation is left unchanged |
| test_decode_compressed_and_uncompressed_rle | Compressed and uncompressed RLE decode correctly |
| test_decode_bad_input | Missing or malformed segmentations give no mask or an empty one |
| test_polygon_centroid | A square's centroid is its center, in either winding |
| test_centroid_of_two_polygons_is_area_weighted | Several polygons give an area-weighted centroid |
| test_centroid_of_degenerate_polygon_uses_its_points | A zero-area polygon uses the mean of its points |
| test_rle_centroid | RLE centroids; an empty mask gives none |
| test_overlay_all_masks_fills_each_annotation | All masks are filled in their category color; the image is unchanged |
| test_overlay_single_mask | A single polygon or RLE mask is filled |
| test_draw_mask_border | Polygon and RLE borders are drawn, in place or on a copy |
| test_draw_centroid_and_corner_markers | Centroid labels stay inside the image; corner markers are drawn |

## test_mesonets.py

Tests `geomaps/ISUSM.py`, `KSMESONET.py`, `SDMESONET.py`, `AZMET.py` and `NEMESONET.py`: station lists, observations, time zones, missing values, request chunking, parameter checks and camera images for the five weather networks. Uses real saved server responses; no network access.

| Test | What it checks |
| --- | --- |
| test_isusm_stations | ISU Soil Moisture stations load with ID, name, location, online flag and station page link |
| test_isusm_hourly | Hourly requests use local midnight in UTC; times are Iowa local and UTC; -99 becomes empty; quality flags stay text |
| test_isusm_daily | Daily data has one row per date with values and quality flags |
| test_isusm_minute_requests_are_chunked | Long minute-data ranges are split into 7-day requests |
| test_isusm_errors | An unknown data type or a non-CSV response raises an error |
| test_isusm_empty_response | An empty response gives an empty table with the time columns |
| test_ks_stations_with_availability | Kansas stations load with county, abbreviation, location and data start/end dates per data type |
| test_ks_stations_without_availability | Stations still load when the availability table fails, and the failure is logged |
| test_ks_hourly | Hourly request range, Central Standard Time and UTC columns, and "M" becomes empty |
| test_ks_daily_dates_shift_back_one_day | Each daily value is dated the day before the service's timestamp |
| test_ks_requests_are_chunked | Ranges longer than the record limit are split into several requests |
| test_ks_errors | An unknown data type or an unexpected response raises an error |
| test_sd_stations | SD stations load from the station page with active/inactive status, location, UTC offset and dashboard link |
| test_sd_station_code_and_timezone | The station number is read from a dashboard link; UTC offsets map to Chicago or Denver time |
| test_sd_history | The 48-hour history has one column per variable with units in the name, local and UTC times, and units in attrs |
| test_sd_column_names | Known and unknown series names and units become readable column names |
| test_sd_station_images | Camera views list direction, still image and time-lapse links; a page without cameras gives none |
| test_sd_page_without_section_headings | A station table without Active/Inactive headings is still read |
| test_az_stations | AZMet stations load without the test station, with station page links |
| test_az_daily | Daily request URL and one row per date with numeric values |
| test_az_hourly_keeps_codes_as_text | Hour codes such as "0100" stay text; times are Arizona local and UTC |
| test_az_missing_values_become_empty | -999, -9999 and -99999 become empty |
| test_az_chunks | Long daily and 15-minute ranges are split into requests; no dates uses the API default |
| test_az_errors_and_empty | An unknown data type raises an error; an empty response gives the time columns and keeps the API errors |
| test_ne_stations | NE stations load with ID, name, time zone, station page link, elevation in feet, soil depths and sensors |
| test_ne_station_history | Station history request, one column per variable, low/high columns for ranges, local and UTC times, units in attrs |
| test_ne_soil_history | Soil history has one column per sensor depth plus precipitation |
| test_ne_wind_history_and_rose | Wind time series and wind rose by direction and speed bin |
| test_ne_station_images | Latest camera images for every station are read from a station page; a page without the table raises an error |
| test_ne_parameter_checks | Invalid resolution, period, aggregate, period for a resolution, or custom period without dates raise errors before any request |
| test_ne_period_rules_can_be_turned_off | Requests are sent unchecked when period rules are turned off |
| test_ne_soil_and_wind_checks | Invalid soil measurement or wind source raise errors |
| test_ne_fetch_json_drops_empty_params | Empty request parameters are left out of the URL |

## test_ml_helpers.py

Tests `ml_core/ml_helpers.py`: the shared point-prompt protocol, category colors, mask-to-polygon conversion and COCO output.

| Test | What it checks |
| --- | --- |
| test_centroids_to_pixels | Normalized centroids convert to pixel coordinates |
| test_sample_pooled_prompts_all_when_under_caps | All positives and negatives are used when under the caps |
| test_sample_pooled_prompts_negatives_capped_by_balance | Negatives are capped at negative balance x positives |
| test_sample_pooled_prompts_caps_positives_and_negatives | Positives are capped at the maximum and negatives follow |
| test_sample_pooled_prompts_no_positives | A category with no centroids gives no prompts |
| test_sample_pooled_prompts_seeded_draw_repeats | The same seed gives the same draw |
| test_sample_pooled_prompts_string_keys | Centroids stored with string keys give prompts |
| test_build_centroid_point_prompts_tensors | Prompts come back as float and int64 tensors and repeat with the fixed seed |
| test_get_color_for_category | Each category has its color; unknown categories are gray |
| test_init_coco_structure | A COCO structure is created with the given or default categories |
| test_mask_to_polygon_square_and_hole | A square with a hole gives an outer and an inner polygon |
| test_mask_to_polygon_drops_small_and_empty | Small regions and empty masks give no polygons |
| test_add_coco_entries_and_save | Image and annotation entries have the right IDs, area and box, and save to predictions.json |
| test_skipped_images_are_listed | Skipped images are written to skipped_images.csv with the reason; an empty list removes an old file |
| test_skipped_list_that_cannot_be_written | A list that cannot be written is reported |

## test_ml_image_processing_dlg.py

Tests `dialogs/ML_image_processing/ML_ImageProcessingDlg.py`: the ML Image Processing dialog. Its tabs (a missing or broken tab is skipped), tab plugins, the train and segment signals, opening with missing or damaged settings, the settings collected from the tabs, the values the main window reads, keys that must not close it, and the combined COCO file.

| Test | What it checks |
| --- | --- |
| test_opens_with_every_tab | All six tabs are added in order |
| test_missing_or_damaged_settings_open_from_the_template | Missing, empty, damaged or empty-object settings open from the template, which is saved |
| test_saved_settings_are_kept | Saved settings are loaded |
| test_signals_are_forwarded | The tabs' train and segment signals reach the dialog's signals |
| test_values_collected_from_the_tabs | The settings are collected from the Train Model and Segment Images tabs; accept() saves them |
| test_values_without_tabs | With no tabs loaded the given settings come back unchanged |
| test_values_read_by_the_main_window | The output options, TTA (SegFormer only), categories and models the main window reads |
| test_escape_and_enter_do_not_close | Escape and Enter do not close the dialog; Close does |
| test_missing_or_broken_tabs_are_skipped | A tab with no module, no .ui file or a broken class is skipped and logged |
| test_dev_reload_reimports_the_tab | With dev reload on, tab modules are imported again from disk |
| test_plugins | Plugin tabs are added with an asterisk; a broken plugin is skipped |
| test_load_config_from_json | Missing, invalid or unreadable files give empty settings |
| test_find_coco_products | Every COCO Products folder under a root is found |
| test_combined_coco_file | The combined COCO file has the images, polygons, boxes, areas and categories |

## test_ml_image_segmentation.py

Tests `ml_core/ml_image_segmentation.py`: the segmentation settings, the missing-file check, the dispatcher for SAM2, SegFormer and YOLO over one or several folders, the season filter, cancel, the summary message, SAM2 category checks, SegFormer errors, and the ROI feature export pass. The inference engines are stand-ins and the stand-in sam2 package is used (sam2_stub.py).

| Test | What it checks |
| --- | --- |
| test_settings_from_cfg | Settings are read from the given config; one folder is used when no list is given |
| test_settings_from_saved_file | Settings are read from the saved site_config.json |
| test_missing_input_folder_is_reported_and_stops | A missing image folder is reported and nothing is segmented |
| test_unset_model_file_is_reported | An unset model file is reported and no progress wheel opens |
| test_unknown_mode_opens_no_wheel | An unknown mode raises an error before the progress wheel opens |
| test_segformer_one_folder | SegFormer loads once with test-time augmentation and segments the folder; the summary says the category was found in all images |
| test_sam2_several_folders_get_their_own_output | Several folders each get their own output folder and the counts are added up; SAM2 is given a cancel check |
| test_yolo_per_folder | YOLO runs per folder and missing folders are skipped |
| test_yolo_without_ultralytics | Without ultralytics the user is told and the wheel closes |
| test_season_filter | Only images from the selected seasons are segmented |
| test_summary_messages | No images, category never found, cancelled runs and skipped unreadable images each get the right message |
| test_closing_the_wheel_stops_after_the_folder | Closing the progress wheel stops after the current folder and reports the cancel |
| test_sam2_category_not_in_model | A category the SAM2 model was not trained on is reported with the model's category |
| test_sam2_category_without_centroids | A category with no training centroids is reported |
| test_sam2_category_check_skipped | The category check is skipped in test mode or with no category; otherwise the available IDs are listed |
| test_segformer_engine_cannot_load | A SegFormer model that cannot load is reported as an unexpected error |
| test_segformer_error_during_run | A SegFormer error during the run is reported and the wheel closes |
| test_roi_features_after_segmentation | ROI features are exported once for all folders into the shared roi_features folder |
| test_roi_features_messages | No saved masks, no segmented images, partial results, cancel and failures each give the right message |
| test_sensor_file_choice | The sensor file comes from the settings, the data folder, a chooser when there are several, or a file dialog when there are none |
| test_sensor_analysis_report | The sensor analysis report is written beside the images; failures are reported without stopping |
| test_real_yolo_engine_segments_every_folder | With the real YOLO engine, every folder is segmented, one summary is shown, and ROI features are read from the engine's " (yolo)" output folders |

## test_ml_model_training.py

Tests `ml_core/ml_model_training.py`: the training settings, merging categories, the training dispatcher for SAM2, SegFormer (with and without LoRA) and YOLO, and how SegFormer failures are reported in the GUI and from the command line. SegFormer trains for real on the CPU with a very small model; the SAM2 and YOLO trainers are stand-ins.

| Test | What it checks |
| --- | --- |
| test_reads_given_settings | Settings come from the given site config |
| test_reads_saved_settings_file | Settings come from the saved site_config.json, with defaults for missing keys |
| test_normalize_files | Nested folder and annotation lists are flattened |
| test_build_unique_categories_merges_and_skips_conflicts | Categories are merged across files; conflicting IDs, names and bad entries are skipped |
| test_build_unique_categories_unreadable_file | An unreadable annotation file stops SegFormer with a clear error |
| test_target_category_checks | A missing training category, or one not in the annotation files, stops SegFormer with a clear error |
| test_sam2_mode_hands_settings_to_trainer | SAM2 mode passes the site config to the SAM2 trainer and makes no output folder of its own beside the trainer's |
| test_unknown_mode | An unknown training mode raises an error |
| test_yolo_without_ultralytics_says_so | Without ultralytics the user is told and YOLO training does not start |
| test_yolo_mode_runs_trainer | YOLO mode runs the YOLO trainer and makes no output folder of its own |
| test_segformer_training | SegFormer trains into one timestamped output folder and saves a ranked checkpoint with the categories |
| test_segformer_training_with_lora | SegFormer with LoRA saves the LoRA settings and adapter weights in the checkpoint |
| test_run_segformer_lora_defaults | Unset LoRA settings come from the defaults |
| test_segformer_setup_errors_from_command_line | From the command line, setup errors stop with the message |
| test_unexpected_segformer_error_from_command_line | From the command line, an unexpected error is wrapped with its cause |
| test_segformer_error_in_gui_shows_message | In the GUI, SegFormer errors are shown in a message box |
| test_output_folder_error_is_reported | A models folder that cannot be made is reported |

## test_model_card.py

Tests `ml_core/model_card.py`: the Hugging Face style model card (Markdown) and its PDF, using real PhenoCam and USGS image names.

| Test | What it checks |
| --- | --- |
| test_parse_timestamp | Dates and times are read from PhenoCam and camera names; invalid or missing ones give none |
| test_parse_timestamp_usgs | Dates and times are read from USGS names |
| test_fmt | Numbers are formatted and non-numbers shown as N/A |
| test_coverage | Date range, months and times of day are found from the image names |
| test_metrics_table | The metrics table lists the saved model and final epoch values |
| test_card_front_matter | The metadata header names the license, base model and target tag |
| test_card_body_values | The card shows the run's categories, prompts, data, training, platform and metrics |
| test_card_limitations | Limited times of day, missing months and small validation sets are listed |
| test_card_with_minimal_info | A card is written when the run gives almost no information |
| test_inline_markdown | Links, placeholders, code marks and non-Latin-1 characters are converted for the PDF |
| test_front_matter_split_and_rows | The metadata header is split off and read into rows |
| test_write_model_card_writes_markdown_and_pdf | The Markdown card and a PDF beside it are written |
| test_write_model_card_without_pdf | The PDF can be turned off |

## test_model_config_manager.py

Tests `dialogs/ML_image_processing/model_config_manager.py`: the ML site configuration template, defaults, loading, saving, updating and backup.

| Test | What it checks |
| --- | --- |
| test_template_version_and_structure | The template carries the software version and the model and path sections |
| test_template_is_a_new_copy_each_time | Changing one template does not change the next |
| test_get_default | Defaults are read from the template |
| test_get_default_unknown_key_uses_fallback | An unknown key gives the fallback |
| test_defaulted_keys_are_all_in_the_template | Every defaulted key is in the template |
| test_set_defaults_matches_template_values | Defaults match the template values |
| test_set_defaults_covers_output_and_blob_settings | Probability-map, diagnostic-panel and blob settings get defaults |
| test_set_defaults_overwrite_resets_values_but_keeps_site_keys | Overwriting resets training settings and keeps site and folder settings |
| test_set_defaults_without_overwrite_fills_only_missing_or_empty | Without overwrite, only missing or empty values are filled |
| test_set_defaults_lists_are_not_shared_between_configs | Default lists are not shared between configurations |
| test_set_defaults_nested_load_model | SAM2 checkpoint and model config defaults are filled in load_model |
| test_set_defaults_with_load_model_null | A null load_model section is replaced instead of crashing |
| test_flatten_nested_dicts_and_lists_of_dicts | Nested settings flatten to dotted and indexed names |
| test_flatten_keeps_empty_lists | Empty lists are kept when flattening |
| test_load_existing_config | An existing configuration file is read |
| test_load_missing_file_creates_folders_and_template | A missing file is created with the template |
| test_load_empty_or_invalid_file_writes_template | An empty or invalid file is replaced with the template |
| test_load_as_dataframe | The configuration loads as a one-row table |
| test_load_errors | A missing path or unknown return type is an error |
| test_save_template | The template is saved with defaults |
| test_save_config_round_trip | A saved configuration reads back the same; saving nothing is an error |
| test_update_config_keeps_template_order_and_overlays | Updates keep template order, existing values and new values |
| test_update_config_without_save_or_path | Updates without saving work; saving without a path is an error |
| test_backup_config | The configuration is backed up and loaded |
| test_backup_config_missing_or_invalid | A missing or invalid file gives an empty configuration |

## test_model_training_visualization.py

Tests `ml_core/model_training_visualization.py`: training graphs, rule-based training diagnostics, recommendations for the next run and the PDF report, on made-up training curves whose diagnosis is known. Every test checks that no figure is left open.

| Test | What it checks |
| --- | --- |
| test_init_creates_graphs_folder_and_sorts_categories | The graphs folder is created and categories are sorted by ID |
| test_make_title | Graph titles carry the site and model names |
| test_info_box_lists_only_given_values | The settings box lists only the values given |
| test_accuracy_and_loss_curves | Accuracy and loss graphs are saved with the site and learning rate in the name |
| test_curves_with_no_data_write_nothing | Graphs with no data are skipped |
| test_loss_curves_are_downsampled | Long loss series are reduced to the plotting limit |
| test_confusion_matrix | The confusion matrix, plain and normalized, is saved with sample weights |
| test_confusion_matrix_with_one_class_present | A confusion matrix with only background is drawn |
| test_score_curves | Precision-recall, ROC and F1 curves are saved with sample weights; no prefix or no data saves nothing |
| test_score_curves_convert_class_ids_to_binary | Category IDs are treated as background and target |
| test_epoch_metric_curves_truncate_mismatched_lengths | IoU and Dice curves with mismatched lengths are cut to the shorter one |
| test_insufficient_data | Too little data gives a warning and no recommendations |
| test_good_convergence | Good curves are reported as good convergence |
| test_overfitting | A large train/validation gap is overfitting, with weight decay and image count recommendations |
| test_underfitting_with_low_learning_rate | Low validation accuracy is underfitting, with learning rate and epoch recommendations |
| test_overfit_and_underfit_together_is_a_pipeline_mismatch | Overfitting and underfitting together point to a train/validation pipeline mismatch |
| test_instability | A noisy validation curve is reported as unstable |
| test_loss_divergence | Validation loss rising while training loss falls is reported |
| test_dice_is_used_when_train_and_val_dice_are_given | Diagnostics use Dice when train and validation Dice are given |
| test_low_iou_and_dice_findings | Low IoU and Dice are reported |
| test_small_validation_set | Small validation sets are reported with what they cannot resolve |
| test_threshold_offset_matters_only_with_a_dice_gain | A threshold away from 0.50 is reported only when it changes Dice enough |
| test_settings_recommendations | Early stopping and scheduler patience recommendations |
| test_still_improving_recommends_more_epochs | A still-falling loss recommends more epochs, with the time it will take |
| test_save_training_report_pdf | The PDF training report is written |
| test_save_training_report_with_no_epochs | No PDF is written when training stopped before the first epoch |

## test_neon_api.py

Tests `neon/NEON_API.py`: field site metadata (page link, download, CSV check and parsing), NEON API requests and errors, available months, product abstract, the PhenoCam site table, the latest PhenoCam image, product data downloads (FetchData) and the nitrate CSV. Uses real saved server responses and stand-ins for neonutilities; no network access. Runs in a temporary GRIME-AI folder.

| Test | What it checks |
| --- | --- |
| test_is_valid_csv_real_metadata | The real field site metadata passes the CSV check |
| test_is_valid_csv_rejects | HTML, header-only and uneven files fail the CSV check |
| test_find_field_index | Columns are found with or without the field_ prefix; a missing column raises an error |
| test_parse_real_metadata | Field sites are read with ID, name, PhenoCam site and latitude |
| test_parse_metadata_with_field_prefix | Metadata with field_ column names is read the same way |
| test_parse_metadata_invalid_or_missing_columns | An HTML file raises an error; a CSV without the needed columns gives no sites |
| test_defaults_and_setters | Default server, custom server and API token header |
| test_token_and_server_from_key_manager | The NEON token and server are read from the saved API keys |
| test_get_json_success_sends_token | API requests send the token and return the site data |
| test_get_json_failures | Bad token, HTTP errors, non-JSON responses and connection errors give a clear error message |
| test_available_months_real | Available months are listed for a site and product; unknown products or errors give none |
| test_product_abstract_real | The product abstract is returned; an unknown product gives none |
| test_fetch_field_site_table_url_real_page | The metadata download link is found on the explore-field-sites page |
| test_fetch_field_site_table_url_no_link | A page without the link gives none |
| test_download_field_site_metadata | The metadata CSV is downloaded to Downloads/NEON/Metadata |
| test_download_field_site_metadata_failure_leaves_no_file | A failed download raises an error and leaves no partial file |
| test_read_field_site_table_end_to_end | Page link, download and parsing give the list of sites |
| test_read_field_site_table_unreachable_or_no_link | An unreachable site or missing link gives an error code and no sites |
| test_scrape_phenocam_table_real | The PhenoCam site table gives location, elevation, description and link per camera |
| test_scrape_phenocam_table_without_table | A page without the table raises an error |
| test_download_latest_image | The latest PhenoCam image for a NEON site downloads as a pixmap; a missing image gives 404 |
| test_download_latest_image_server_error_and_no_connection | A server error gives its status and no image; no connection gives -1 |
| test_is_valid_csv_strips_bom_and_handles_unsniffable_text | A byte order mark is ignored, a one-column file passes and blank lines fail |
| test_key_manager_failure_keeps_defaults | Unreadable API key settings leave no token and the default server |
| test_field_site_table_url_uses_last_of_several_links | With several metadata links the last one is used |
| test_read_field_site_table_bad_csv | A downloaded file that is not a CSV gives error code -2 and no sites |
| test_scrape_phenocam_table_skips_short_and_bad_rows | Rows with missing columns or non-numeric coordinates are skipped; a camera without a link has none |
| test_fetch_data | Product zips are downloaded to the Scratchpad, stacked, moved to the product folder and the Scratchpad is cleared; the progress bar runs to 100 and closes |
| test_fetch_data_sends_token | The NEON token is passed to the download |
| test_fetch_data_without_scratchpad_setting | Without a Scratchpad setting the GRIME-AI Scratchpad folder is used |
| test_fetch_data_download_failure | A failed download gives -1 with the reason and closes the progress bar |
| test_fetch_data_nothing_stacked | No stacked files gives -1 with the reason |
| test_parse_nitrate_csv | Nitrate rows are read with blank values as 0.0 |
| test_parse_nitrate_csv_header_only | A nitrate file with no data rows gives an empty list |

## test_openstreetmap_viewer.py

Tests `geomaps/openstreetmap_viewer.py`: the OpenStreetMap map widget. The generated map page and the local server that returns it, shutting down, operations queued until the map is ready, the JavaScript each map call sends, the station pins of each mesonet network, the events from the page, the remembered layer choices, the watershed tiles and click lookups, and links opened in the browser. The web view is a stand-in (Qt WebEngine is not needed); the local server is real; the USGS service gives set answers.

| Test | What it checks |
| --- | --- |
| test_page_written_and_loaded | The map page is written with Leaflet, the icons and the settings, then loaded |
| test_server_returns_the_page | The local server returns the map page, or 404 when it is gone |
| test_server_returns_files | The local server returns resource files |
| test_server_watershed_routes | Watershed tile and lookup requests go to the watershed code |
| test_cancelled_requests_are_not_errors | Requests the map cancels are not reported; other errors are |
| test_cleanup | Closing stops the server and removes the page; a second cleanup does nothing |
| test_cleanup_releases_the_port | Shutting down releases the server's port |
| test_cleanup_survives_a_locked_page_file | A page file that cannot be removed does not stop shutdown |
| test_operations_wait_for_the_map | Map calls wait until the map is ready, then run in order |
| test_failed_load_and_timeout | A failed load or a timeout reports the map as not ready |
| test_console_messages_printed | Page console messages are printed with their level |
| test_set_center | Centering, with a pin whose popup text has quotes, backslashes and line breaks |
| test_add_pin | Pins: popup text escaped, colors such as usgs-green found, groups and clusters |
| test_add_geojson_with_line_breaks | GeoJSON with line breaks, quotes and backslashes reaches the page intact |
| test_marker_layer_calls | Marker layers, colors, box select, bounds events, clearing a group and redrawing watersheds |
| test_svg_icon_markers | SVG icon pins: size, anchor, group and cluster |
| test_no_stations_no_pins | No stations, no pins |
| test_sd_mesonet_pins | SD Mesonet pins: popup text escaped, station link, empty values left out |
| test_ne_mesonet_pins | NE Mesonet pins with the corn icon or the red pin |
| test_azmet_pins | AZMet pins; a station without an elevation shows none |
| test_kansas_pins | Kansas Mesonet pins with the data period and metadata link |
| test_stations_with_gaps_in_the_table | Stations with no name or link in the table get the default name and no link |
| test_isu_soil_moisture_pins | ISU Soil Moisture pins |
| test_events_from_the_page | Pin clicks, map bounds and box selections reach Python |
| test_layer_choices_saved_and_restored | Layer panel choices are saved and restored |
| test_bad_layer_file_ignored | An unusable layer choices file is ignored |
| test_layer_choice_not_saved | A layer choice that cannot be saved is reported and still applied |
| test_real_settings_path | Layer choices are kept in the user's settings folder |
| test_icon_files | Pin icon files are found; retina, shadow and other files are skipped |
| test_icon_folder_missing | A missing icon folder gives the default pin instead of a crash |
| test_icon_javascript | Icon definitions, with and without the shadow; missing icon files are skipped |
| test_shapefile_path | Shapefile paths |
| test_watershed_levels_by_zoom | Watershed levels drawn at each zoom |
| test_watershed_fetch | Watershed images are fetched from USGS; non-image replies are reported |
| test_watershed_tile | A rejected custom line style falls back to the USGS style, once |
| test_watershed_tile_styled_ok | A tile in the custom line style |
| test_watershed_tile_unavailable | Bad requests, no image and no network give a blank tile, logged once |
| test_pick | Watershed attributes are found ignoring case and punctuation |
| test_watershed_lookup | A click lookup lists the watersheds, finest first |
| test_watershed_lookup_problems | Bad requests, no network and USGS errors give a message |
| test_watershed_settings_in_the_page | The watershed settings reach the page |
| test_clicked_links_open_in_the_browser | Clicked links open in the browser |
| test_other_navigation_stays_in_the_map | Other navigation stays in the map |
| test_value_check | Missing, empty and NaN values are left out of popups |

## test_phenocam.py

Tests `phenocam/Phenocam_API.py` and `phenocam/PhenoCam.py`: the PhenoCam API client (pages, all records, counts, Excel export) and the daily browse-page scraper with its time filter and image count. Uses real saved server responses; no network access.

| Test | What it checks |
| --- | --- |
| test_get_cameras_requests_all_records | The first page gives the count, then all camera records are requested |
| test_get_cameras_first_page_only | Only the first page is requested when all records are not wanted |
| test_get_roilists | ROI lists are requested with all records |
| test_camera_count_and_endpoints | Camera count, endpoint names and endpoint URLs; an unknown endpoint raises an error |
| test_fetch_plain_list_response | A response that is a plain list is flattened into columns |
| test_get_cameras_with_counts | Cameras are listed with their image counts |
| test_export_dailycounts | Daily counts are saved to Excel with renamed columns; no data writes no file |
| test_export_all_to_excel | Every endpoint is saved to its own Excel file |
| test_visible_images_whole_day | A 00:00 to 00:00 window lists every image of the day with its full link and time |
| test_visible_images_time_window | Only images inside the time window are listed |
| test_visible_images_strict_seconds | With the strict time filter, an image seconds past the end time is left out |
| test_visible_images_redirect_means_no_images | A redirect away from the day page gives no images |
| test_visible_images_server_error | A server error gives no images |
| test_image_count_over_days | Images are counted over several days, one browse page per day |
| test_close_chrome_driver_without_driver | Closing the browser driver when none was started does nothing and raises no error |
| test_daily_list | The daily image list adds, returns and clears visible and IR images |

## test_plugins.py

Tests `plugins.py`: drop-in plugins. Finding plugins in the plugins folder (loose files and plugin folders, which file a folder loads, what is skipped and why), the surfaces a plugin asks for, the plugin_lib version a plugin needs, each plugin folder loaded as its own package (helper modules of the same name in two plugins kept apart), building a plugin's widget, opening it in its own window, and per-plugin settings bound to widgets.

| Test | What it checks |
| --- | --- |
| test_no_plugins_folder | No plugins folder finds nothing |
| test_loose_files_and_folders | Loose files and folders are found, sorted by title, by surface; hidden, private, plugin_lib and ambiguous folders are skipped |
| test_plugins_that_are_skipped | No PLUGIN dict, a wrong API version, no class, or an error on import skips a plugin with the reason |
| test_plugin_lib_version | A plugin needing a missing, older or unreadable plugin_lib is skipped |
| test_unreadable_plugin_folder | A plugin folder that cannot be listed is skipped |
| test_load_widget_with_ui_and_post_methods | The widget is built with its parent, its .ui file and its post methods |
| test_missing_ui_file | A missing .ui file is reported |
| test_plugin_imports_its_own_module | A plugin in a folder imports its own modules from its folder's package; the folder is not put on sys.path |
| test_plugins_with_same_helper_names_keep_their_own | Two plugins with helper modules of the same name each get their own, at load time and in later imports |
| test_plugin_helpers_import_their_siblings | A plugin's modules import each other, by name or relatively |
| test_plugin_that_fails_to_load_leaves_nothing_behind | A plugin that fails while loading is skipped and leaves no module behind |
| test_package_names | Each plugin folder's package name |
| test_open_in_window | A plugin opens in its own window at its requested size and is released when closed |
| test_open_in_window_sizes | Window sizes are kept inside the screen; an invalid size is ignored |
| test_open_in_window_failure | A plugin that cannot be built is reported |
| test_settings_file_and_defaults | Settings are named after the plugin, saved in Settings, and start empty when damaged |
| test_settings_that_cannot_be_saved | Settings that cannot be saved are reported |
| test_settings_folder_fallback | Without an application folder, settings sit beside the plugin |
| test_bound_widgets_restore_and_save | Bound text fields, check boxes, combos, spin boxes, sliders and text boxes are restored and saved |
| test_bound_splitter_and_unsupported_widgets | Splitters are saved; unsupported widgets and bad saved values are reported |

## test_pointer_slider.py

Tests `dialogs/triage/PointerSlider.py`: the Too bright / Too dark brightness sliders. Sizes, value to position and back, clicking and dragging to move the pointer, other buttons and a disabled slider, and painting (each limit's pointer and colored track, disabled colors, the focus box).

| Test | What it checks |
| --- | --- |
| test_sizes | Size hints and size policy |
| test_value_and_position | Values and positions convert both ways, clamped, for any range |
| test_click_and_drag_move_the_pointer | Clicking and dragging move the pointer; release ends the drag |
| test_other_buttons_and_disabled_slider | Other buttons and a disabled slider leave the value alone |
| test_keyboard | Arrow keys move the pointer |
| test_too_bright_painting | Too bright: pointer above, track colored from the pointer to the maximum |
| test_too_dark_painting | Too dark: pointer below, track colored from the minimum to the pointer |
| test_unknown_or_missing_kind_is_too_bright | A missing or unknown limit is drawn as Too bright |
| test_disabled_colors | A disabled slider is drawn gray |
| test_no_colored_part_at_the_end | At the maximum, Too bright has no colored part |
| test_focus_box | A dotted box marks keyboard focus |

## test_process_image.py

Tests `ProcessImage.py`: edge and feature detection (Canny, Sobel, Laplacian of Gaussian, SIFT, ORB) on synthetic images with known edges, and the conversion of results to images for display.

| Test | What it checks |
| --- | --- |
| test_canny_finds_the_step_edge_only | Canny finds the one edge in a step image |
| test_canny_swaps_reversed_thresholds | Reversed Canny thresholds give the same result |
| test_canny_uses_the_edge_dialog_kernel | Canny uses the Edge Detection dialog's kernel size; invalid sizes fall back to 3 |
| test_process_canny_pixmap_and_overlay_leave_input_unchanged | Canny display and contour overlay leave the source image unchanged |
| test_threshold_range | The threshold range is ±33% of the threshold |
| test_sobel_on_a_ramp | Sobel of a ramp gives the known gradient |
| test_sobel_invalid_kernel_falls_back_to_3 | An invalid Sobel kernel size falls back to 3 |
| test_process_sobel | Sobel X, Y and magnitude display at the image's size |
| test_process_sobel_unknown_method_is_empty | An unknown Sobel method gives an empty image |
| test_gradient_magnitude | Gradient magnitude is computed |
| test_to_u8_keeps_both_edge_polarities | Negative and positive gradients both display, clipped at 255 |
| test_pixmaps_copy_the_buffer | Displayed images keep their colors after the source array changes; empty arrays give empty images |
| test_log_marks_the_step_edge | Laplacian of Gaussian marks the step edge and nothing else |
| test_log_flat_image_has_no_edges_and_pad_keeps_size | A flat image has no edges; padding keeps the image size |
| test_laplacian_response_and_pixmap | Laplacian works on gray and color images, with and without Gaussian smoothing |
| test_keypoints_are_drawn_on_a_copy | SIFT and ORB keypoints are drawn on a copy of the image |
| test_keypoints_on_gray_input | SIFT and ORB accept a gray image |
| test_process_sift_and_orb | SIFT and ORB display at the image's size |
| test_image_alignment_recovers_a_shift | Alignment to a reference image undoes a 10-pixel shift |

## test_q_progress_wheel.py

Tests `QProgressWheel.py`: the progress wheel. The console version used with no display (bar on a terminal, every 5% otherwise), and the windowed one: range and value kept in order, title, percent or value text, each bar style painted, closing, and the format and color settings.

| Test | What it checks |
| --- | --- |
| test_headless_check | Offscreen or no application counts as no display |
| test_desktop_platform_is_not_headless | A desktop platform counts as a display |
| test_console_wheel_prints_every_five_percent | The console wheel prints every 5% |
| test_console_wheel_settings | The console wheel keeps range and value in order, takes the window and style settings, and closes once |
| test_console_wheel_range_clamps_the_value | A new range keeps the value inside it |
| test_console_wheel_on_a_terminal | On a terminal the console wheel draws a bar |
| test_console_wheel_survives_a_broken_terminal | A broken terminal or close callback does not stop the work |
| test_windowed_wheel | The windowed wheel's title, range and value |
| test_text_formats | Percent, value and maximum text, decimals, and no text |
| test_every_bar_style_paints | Every bar style paints at the start, middle and end |
| test_range_not_starting_at_zero_paints | A range that does not start at 0 paints |
| test_colors | Data colors and the gradient for each style |
| test_dark_theme | Dark and light backgrounds |
| test_closing | Closing calls the close callback once; later calls are ignored |
| test_qt_errors_are_ignored | Qt errors from a deleted window are ignored |

## test_recipe_manager.py

Tests `recipe_manager/recipe_manager.py`: recipes (study-site folder sets), re-rooting, the recipe store and the models folder lookup. Runs in a temporary GRIME-AI folder. The Recipe Manager dialog is tested in test_recipe_manager_dialog.py.

| Test | What it checks |
| --- | --- |
| test_os_path_and_dates | Paths use the system's separators; stored dates display correctly |
| test_button_styles_use_the_color | Button styles are built from the given color |
| test_field_tables_are_consistent | Every folder field has a recipe attribute and no field is listed twice |
| test_derive_from_root_fills_every_subfolder | Every subfolder is filled as root/default; image input follows test images |
| test_derive_from_root_keeps_filled_fields_unless_overwriting | Fields the user set are kept unless resetting |
| test_derive_from_root_without_root_does_nothing | With no root, nothing is filled |
| test_rebase_path | Paths under the old root move to the new root; similar names and other paths are left alone |
| test_rebase_path_case_follows_os | Root matching ignores case on Windows only |
| test_rebase_subfolders | Every subfolder under the old root moves; others stay |
| test_to_dict_from_dict_round_trip | A recipe saves and loads unchanged |
| test_from_dict_old_videos_gifs_field_and_unknown_keys | Old recipes with one Videos/GIFs folder load into both fields |
| test_store_default_path_is_settings_folder | Recipes are kept in the Settings folder |
| test_store_save_and_load | Recipes and the active recipe save and load |
| test_store_corrupt_file_starts_empty | An unreadable recipes file starts an empty store |
| test_store_wrong_shape_file_starts_empty | A recipes file of the wrong shape starts an empty store |
| test_store_remove_clears_active | Removing the active recipe leaves none active |
| test_store_unique_name | Duplicate names get (2), (3) and so on |
| test_models_root_from_active_recipe | The models folder comes from the active recipe |
| test_models_root_falls_back_to_default | With no active recipe or an empty models field, the default models folder is used |

## test_recipe_manager_dialog.py

Tests the Recipe Manager dialog in `recipe_manager/recipe_manager.py`: New/Add, Duplicate, Delete (one or all), Set Active, Use No Recipe, renaming, root changes, Reset, Browse, Save and the close prompt. Runs offscreen with set answers for message boxes and folder pickers, in a temporary GRIME-AI folder.

| Test | What it checks |
| --- | --- |
| test_first_time_user_sees_empty_page | With no recipes the guidance page shows and list actions are off |
| test_opens_on_active_recipe_with_star | The active recipe is starred, selected and shown with its folders and dates |
| test_no_active_recipe_selects_first_and_says_so | With none active the first recipe is selected and the label says the normal folders are used |
| test_selecting_nothing_shows_guidance | Clearing the selection shows the select-a-recipe guidance |
| test_theme_flag | Group titles use the light or dark tint |
| test_theme_detected_from_main_window | Dark mode is read from the main window when no flag is given |
| test_button_styles | Outlined and solid button styles use the given color |
| test_first_recipe_added_becomes_active | The first recipe added fills its folders from the root, is saved with dates and becomes active |
| test_second_recipe_does_not_change_active | Adding another recipe keeps the active one |
| test_add_rejects_blank_or_duplicate_name | A blank or existing name is refused with a message |
| test_add_does_nothing_without_draft | Add without a new recipe does nothing |
| test_draft_typing_does_not_touch_dates_or_list | Typing a new recipe's name changes neither dates nor list |
| test_blank_draft_is_dropped_without_asking | An empty new recipe is dropped without a prompt |
| test_draft_with_any_folder_asks_before_discarding | A new recipe with any folder set asks before it is discarded |
| test_discarding_draft_for_another_new | New asks before replacing a filled new recipe |
| test_draft_blocks_list_actions | Duplicate, Set Active, Use No Recipe and Delete do nothing while a new recipe is open |
| test_rename_updates_list_and_modified | Renaming updates the list and the modified date |
| test_rename_to_existing_name_is_ignored | Renaming to another recipe's name is ignored |
| test_renaming_active_recipe_keeps_it_active | A renamed active recipe stays active after saving |
| test_field_edit_updates_recipe | Editing a folder updates the recipe, trimmed |
| test_image_input_follows_test_images | Image input follows Test images while it matches |
| test_image_input_set_apart_stays | An image input set apart is kept |
| test_image_input_does_not_follow_when_autofill_off | Image input does not follow with auto-fill off |
| test_new_root_rebases_subfolders | A new root moves folders under the old root and leaves others |
| test_root_change_with_autofill_off_only_rebases | With auto-fill off a new root only moves existing folders |
| test_same_root_changes_nothing | Committing the same root changes nothing |
| test_reset_restores_defaults | Reset puts every folder back to its root default |
| test_browse_root_and_field | Browse sets the root or a folder; a cancelled pick changes nothing |
| test_duplicate | Duplicate copies the folders under a unique name with new dates |
| test_set_active_and_double_click | Set Active and double-click make a recipe active and signal it |
| test_set_active_needs_a_name | A recipe without a name cannot be made active |
| test_use_no_recipe | Use No Recipe keeps the recipes, makes none active and signals once |
| test_delete_inactive_recipe | Deleting an inactive recipe asks first and leaves the active one |
| test_delete_answer_no_keeps_recipe | Answering No keeps the recipe |
| test_delete_active_with_one_left_activates_it | Deleting the active recipe with one left makes that one active |
| test_delete_active_with_several_left_asks | With several left the user picks the new active recipe or none; cancel picks the first |
| test_delete_last_active_recipe_deactivates | Deleting the only recipe signals that none is active |
| test_ctrl_alt_delete_removes_all | Ctrl+Alt+Delete asks, then removes every recipe |
| test_save_writes_file | Save writes the recipes file and clears the unsaved mark |
| test_save_validates | A blank or repeated name stops the save |
| test_close_without_changes_asks_nothing | Closing with no changes asks nothing |
| test_close_and_save | Closing with Save writes the file |
| test_close_cancel_keeps_dialog_open | Cancel keeps the dialog open |
| test_close_save_with_invalid_recipes_stays_open | A failed save keeps the dialog open |
| test_close_discard_restores_saved_active | Discard restores and signals the saved active recipe |
| test_close_discard_after_activating_from_none | Discard after activating from none signals none active |
| test_open_manager_inside_app | Opening inside GRIME AI uses the Settings recipes file, the theme and the activation callback |
| test_main_parses_dark_flag | The command line passes the dark flag |

## test_roi_analyzer.py

Tests `ROI_Analyzer.py`: loading an image and mask, ROI statistics, greenness, area, dominant colors and the results picture.

| Test | What it checks |
| --- | --- |
| test_generate_file_pairs | JPG images are paired with their _mask.png files; overlays and unpaired files are skipped |
| test_load_data_missing_files | A missing image or mask raises FileNotFoundError |
| test_load_data_unreadable_files | An unreadable image or mask raises ValueError |
| test_load_data_empty_mask | A mask with no ROI pixels raises ValueError |
| test_load_data_resizes_mask_to_image | A mask of a different size is resized to the image |
| test_compute_composite | The composite shows the image inside the mask and white outside |
| test_analyze_roi_flat_region | A flat ROI has its gray level as intensity and 0 entropy and texture |
| test_analyze_roi_two_levels | Entropy of a two-level ROI matches its known value |
| test_compute_greenness_pure_green | Pure green gives GLI and GCC of 1 |
| test_compute_greenness_known_color | GLI and GCC match their formulas for a known color |
| test_compute_mask_area | ROI pixel count, area, image size and ROI percentage are correct |
| test_compute_mask_area_requires_load | Computing the area before loading raises ValueError |
| test_dominant_colors_two_color_roi | K-means, GMM and mean-shift find both colors and their shares |
| test_dominant_colors_exact_for_two_flat_colors | Dominant colors of flat colors are reported exactly |
| test_dominant_colors_more_clusters_than_pixels | Fewer ROI pixels than clusters gives one color |
| test_meanshift_fixed_bandwidth | Mean-shift accepts a fixed bandwidth |
| test_quantile_none_uses_default | No quantile falls back to 0.2 |
| test_get_results_pixmap | The results picture has two panels, or three when an overlay exists |

## test_roi_analyzer_tab.py

Tests `dialogs/ML_image_processing/roi_analyzer_tab.py`: the ROI Analyzer tab. The images folder, image and mask pairs in the filmstrip, thumbnails in batches, analyzing a pair (the metrics shown follow the feature options, the zoomable image and its Display choice, the tinted mask overlay, the swatches), the feature options, and exporting ROI features to CSV and Excel with optional NWIS sensor correlation and the sensor analysis report. Uses the real ROI analyzer on small generated pairs.

| Test | What it checks |
| --- | --- |
| test_opens_with_saved_folder_and_sensor_setting | The saved images folder and sensor setting are restored; the filmstrip is one row high |
| test_sensor_checkbox_saves_the_shared_setting | The sensor checkbox saves the shared setting and enables its button; a save failure is logged |
| test_folder_fills_the_filmstrip | A folder fills the filmstrip with numbered thumbnails and is remembered |
| test_folder_without_pairs_or_missing | A missing folder or one without pairs changes nothing |
| test_browse | Browsing fills the filmstrip; a cancelled browse changes nothing |
| test_thumbnails_load_in_batches | Thumbnails load in batches; a stale batch, missing or unreadable images are skipped |
| test_analyze_fills_metrics_and_images | Analyze fills the region and GLCM metrics, the three Display images, and a swatch bar drawn at the bar's own size |
| test_metrics_follow_the_feature_options | Only selected methods are shown: GLCM off hides it; Gabor and Wavelet add fields, LBP and Fourier add bar charts (Fourier on a log scale) |
| test_texture_failure_leaves_fields_empty | A texture failure leaves those fields empty, keeps the region metrics, and is logged |
| test_display_choice_keeps_zoom | Switching Segmented, Overlay and Original, or the filmstrip image, keeps the zoom |
| test_overlay_is_tinted_inside_the_mask_only | The mask overlay tints only the pixels inside the mask, by the set color and weight |
| test_analyze_messages | No folder, or no pairs, is reported |
| test_analysis_failure_is_reported | An analysis failure is reported from Analyze and from the filmstrip |
| test_filmstrip_click_and_first_show | The first image is analyzed on first show; clicking a thumbnail analyzes it |
| test_feature_options_reanalyze_shown_image | OK in the feature options re-analyzes the shown image; Cancel does not |
| test_sensor_options_open_with_the_images_folder | The sensor options open with the images folder |
| test_swatches_without_analysis | With nothing analyzed, the swatches and the image do nothing |
| test_export_writes_csv_and_excel | The export writes the run-dated CSV and Excel in the correlation folder and closes the wheel |
| test_export_counts_failed_images | Images that cannot be analyzed are counted; Excel off writes the CSV only |
| test_export_messages_and_cancel | No folder or no pairs is reported; a cancelled export says how many images were exported |
| test_export_write_failures | CSV and Excel write failures are reported or logged |
| test_export_with_sensor_data | Sensor values are added from the data folder beside the images and the analysis report is written |
| test_sensor_failures_still_export | A report or correlation failure still exports the features |
| test_sensor_file_not_found_skips_correlation | No sensor file skips the correlation |
| test_sensor_file_set_by_hand | A set sensor file is used, or one is picked when it is missing |
| test_sensor_file_found_beside_images | One file beside the images is used; with several the user picks one |
| test_sensor_folder_chosen_when_none_beside_images | With no data folder the user picks one; a folder without CSV files is reported |

## test_roi_editor_label.py

Tests `dialogs/triage/RoiEditorLabel.py`: the image label with one editable region. Drawing, moving and resizing the region, the cursor for each spot, Esc cancelling a drag, the region in image fractions also when the image is letterboxed, setting and clearing the region, and painting.

| Test | What it checks |
| --- | --- |
| test_draw_a_region | Dragging draws a region, reported in image fractions |
| test_draw_backwards | Dragging up and left draws the same region |
| test_a_click_keeps_the_old_region | A click keeps the old region and reports nothing |
| test_a_click_on_an_empty_image_draws_nothing | A click on an image with no region draws nothing |
| test_move_inside_the_image | Dragging inside moves the region, kept inside the image |
| test_resize_from_each_handle | Each edge and corner resizes the region |
| test_resize_never_below_the_minimum | A region is never resized below the minimum size |
| test_cursor_shows_the_action | The cursor shows the action under the mouse |
| test_escape_cancels_a_drag | Esc cancels a move and nothing is reported |
| test_escape_cancels_a_new_region | Esc cancels a region being drawn |
| test_escape_without_a_drag_is_passed_on | Esc with no drag closes the dialog as usual |
| test_ignored_presses | Right button and no image are ignored |
| test_letterboxed_image | A letterboxed image: presses outside it are ignored, drags are clamped, the region stays on resize |
| test_set_and_clear | Setting and clearing the region |
| test_painting | The region and its handles are painted; no handles while dragging |

## test_roi_feature_extraction.py

Tests `dialogs/ML_image_processing/roi_feature_extraction.py`: settings, capture date from filenames, masked texture features, the feature row, CSV and Excel export, sensor columns and segmentation pairs.

| Test | What it checks |
| --- | --- |
| test_merged_settings_overlays_without_changing_defaults | Given settings are laid over the defaults without changing them |
| test_clustering_settings | Each clustering method gives the right ROI_Analyzer arguments, cluster count and parameter text |
| test_load_and_save_settings | Settings save into site_config.json without touching other tools' settings, and load back |
| test_sister_data_folder_and_sensor_files | The data folder beside images is found; sensor CSV files are listed newest first |
| test_extract_datetime_from_path | Capture date and time come from real USGS, PhenoCam, Reconyx and other filenames |
| test_crop_to_mask | The image is cropped to the mask's bounding box |
| test_masked_glcm_constant_region | A flat region has GLCM contrast 0 and homogeneity 1 |
| test_masked_glcm_checkerboard_ignores_pixels_outside_mask | GLCM contrast of a checkerboard is correct and pixels outside the mask do not change it |
| test_masked_features_empty_mask_give_nan | Every texture feature is blank for an empty mask |
| test_masked_gabor_returns_mean_and_variance_per_frequency | Gabor gives a mean and variance for each frequency |
| test_masked_lbp_is_a_density | The LBP histogram has points + 2 bins and sums to 1 |
| test_masked_lbp_flat_region_uses_real_neighbors | A flat region inside a flat image has only the flat LBP code |
| test_masked_wavelet_constant_region_has_no_detail | A flat region has 0 wavelet detail at every level and band |
| test_masked_fourier_length_and_tiny_region | The Fourier profile has one value per ring; a one-row region gives blanks |
| test_edge_strength_column | The Sobel edge metric is exported as ROI Edge Strength |
| test_texture_features_only_enabled_methods | texture_features computes only the enabled methods, with the same values as the masked functions |
| test_header_default_and_all_textures | Columns follow the settings and end with Status |
| test_compute_row_ok | A row has every column filled with the right values and Status OK |
| test_compute_row_pads_missing_clusters | When fewer clusters are found, the extra cluster columns are blank |
| test_compute_row_failures | A missing, empty or unreadable mask, or a missing image, gives a Failed row with the reason |
| test_export_pairs_csv_and_xlsx | The CSV and Excel files have every row; Excel paths are links and numbers are numbers |
| test_export_pairs_cancel_and_no_excel | Cancel stops the run and keeps the rows done; Excel can be turned off |
| test_export_datasets_combines_datasets | Several datasets go into one CSV and Excel file |
| test_export_datasets_cancel_before_any_row | Cancelling before any row writes no Excel file |
| test_export_datasets_adds_sensor_columns | Sensor readings are added as columns, using the tolerance setting |
| test_with_sensor_columns_failure_returns_rows_unchanged | A sensor correlation failure leaves the features unchanged |
| test_segmentation_pairs | Images are paired with masks from one or more output folders; missing masks, filters and skipped files are handled |

## test_sam2_inference_engine.py

Tests `ml_core/sam2_inference_engine.py`: loading a trained SAM2 checkpoint (weights, centroids, prompt protocol, blob filter settings from the checkpoint, site_config.json or defaults), centroid prompts, segmenting a folder (image types, order, season filter, blob filter modes, cancel), the saved overlay, mask, probability map, panel and COCO file, the category checks, and test mode. SAM 2 is the stand-in in fake_sam2 (sam2_stub.py).

| Test | What it checks |
| --- | --- |
| test_engine_output_folder | The output folder name ends in " (sam2)" |
| test_load_reads_weights_and_settings | Weights, categories, centroids and the prompt protocol are loaded from the checkpoint |
| test_legacy_checkpoint_uses_every_positive | An older checkpoint without a prompt protocol uses every positive centroid |
| test_blob_filter_settings_from_checkpoint | Blob filter mode, radius and statistics come from the checkpoint |
| test_unusable_covariance_falls_back | A covariance that cannot be inverted falls back to the circular filter |
| test_blob_radius_fallbacks | The blob radius comes from the checkpoint, then site_config.json, then the default |
| test_blob_mode_fallbacks | The blob mode comes from the checkpoint, then site_config.json, then the default; a checkpoint without a mode does not turn the filter off |
| test_load_refuses_wrong_checkpoints | Checkpoints without weights, without categories, or from another model type are refused with a clear message |
| test_load_unreadable_checkpoint | A file that is not a checkpoint is refused |
| test_predict_with_centroids | Centroid prompts are passed to the predictor and a mask comes back |
| test_predict_without_prompts | An image with no prompts gives no mask |
| test_empty_prediction | An empty prediction gives an empty mask |
| test_folder_with_the_stand_in_model | A folder is segmented end to end with the stand-in model |
| test_saved_outputs_and_image_order | Overlay, mask, probability map, panel and predictions.json are saved; .jpg, .jpeg and .png are read in sorted order |
| test_season_filter_and_cancel | Only images in the selected seasons are segmented; the cancel check stops the run |
| test_progress_wheel_cancel_and_values | The progress wheel advances per image and closing it cancels |
| test_blob_filter_modes | Circular, none, Mahalanobis and k-nearest-neighbor filters keep the right blobs and fall back when statistics are missing |
| test_every_blob_filtered_out | When every blob is filtered out the image counts as not found |
| test_small_mask_is_resized_and_bad_images_skipped | A small mask is resized to the image; unreadable images are skipped and listed in skipped_images.csv |
| test_no_prediction_is_counted | An image with no prediction is counted as not found |
| test_run_checks_the_category | A category not in the model, or without centroids, is reported |
| test_run_without_target_name_lists_ids | Without a category name the available category IDs are listed |
| test_whole_run | run_sam2_inference segments the folder and returns the counts |
| test_test_mode_writes_composites | Test mode writes the side-by-side composites |
| test_overlay_label_and_border | The overlay has the label and colors only the kept blobs |
| test_flat_probability_map_and_failed_panel | A flat probability map is saved and a failed panel does not stop the run |
| test_outputs_without_probability_map | Outputs are saved when there is no probability map |
| test_matplotlib_helpers | The heatmap and panel helpers write their images |

## test_sam2_trainer.py

Tests `ml_core/sam2_trainer.py`: loss and metric helpers, settings, the full training pipeline (split manifest, seasonal hold-out, prompts, batched training from cached embeddings, validation, checkpoint ranking, re-validation of the best checkpoint, overlays, blob-filter statistics, graphs, report and model card), early stopping, cancel and errors. SAM 2 is replaced by the small stand-in in fake_sam2 (see sam2_stub.py), loaded through the same config file, base checkpoint and predictor calls, so the trainer runs for real on the CPU.

| Test | What it checks |
| --- | --- |
| test_normalize_centroid | Centroids are scaled to 0 to 1; a one-pixel image is an error |
| test_pooled_iou | Pooled IoU with and without sample weights; empty masks give 1 |
| test_dice_and_iou_from_probabilities | Dice, IoU and the Dice loss match hand-worked values |
| test_unwrap_mask | A mask is taken out of a list or tuple; one without a mask is an error |
| test_threshold_optimal_metrics | The F1-optimal threshold, Dice and IoU match hand-worked values |
| test_settings_from_caller | Settings come from the caller's copy, with batch size at least 1 and the overlay mode in lower case |
| test_settings_defaults | Missing settings take their defaults; the old batchSize key is read |
| test_settings_from_hydra_cfg_and_from_disk | Settings come from a Hydra config, or from site_config.json |
| test_output_folder_failure | A models folder that cannot be made leaves no output folder |
| test_overlay_policy | Overlays are written every epoch, every N epochs plus the last, or the last only |
| test_build_unique_categories | Categories are merged; conflicts, bad entries and unreadable files are skipped |
| test_dedupe_centroids_and_diagnostic_report | Nearby centroids are merged and the centroid report is written |
| test_full_training_pipeline | A full run writes the split manifest, ranked checkpoints, overlays, metrics, report, model card and configuration; the image encoder is never trained; the foreground ratio is for the training category only |
| test_two_learning_rates | Each learning rate trains in full and keeps its own checkpoint name and report |
| test_two_categories | Each category trains in full and keeps its own checkpoint name |
| test_ground_truth_prompts_and_per_image_encoding | Ground-truth prompts train and validate; images are encoded one at a time when batch encoding fails |
| test_seasonal_holdout | Hold-out season images are left out and listed in the hold-out CSV |
| test_legacy_knockout_season_key | The old knockout_season setting still holds out a season |
| test_holdout_matching_nothing_warns | A hold-out season with no images gives a warning |
| test_images_without_target_are_skipped | Images without the category are skipped and not retried |
| test_no_training_category | No training category is an error |
| test_unknown_training_category | A training category not in the annotations is an error |
| test_image_removed_after_listing_stops_before_training | An image removed after listing stops training before the model loads |
| test_no_training_images | No training images stops before the model loads |
| test_early_stopping_still_writes_overlays | Early stopping ends training and overlays are still written |
| test_cancel_during_training | Cancelling during training says so and saves nothing |
| test_cancel_during_validation | Cancelling during validation says so |
| test_divergence_stops_training | A NaN loss stops training |
| test_checkpoints_keep_the_best_two | Only the best checkpoints by validation loss are kept and named by rank |
| test_update_checkpoints_with_blob_filter | Blob-filter results are written into the saved checkpoints |
| test_blob_filter_distribution | Blob centroids, covariance, kNN threshold and suggested mode are computed |
| test_blob_filter_mode_suggestion | Few centroids suggest circular, two clusters kNN, one cluster Mahalanobis |
| test_lr_reduction_is_reported | Learning rate reductions are recorded and reported |

## test_sandbar_analyzer.py

Tests `Sandbar_Analyzer.py`: image/mask pairing, internal edges inside the eroded mask, edge statistics and the overlay images, on a synthetic sandbar with one known internal edge.

| Test | What it checks |
| --- | --- |
| test_settings_adapter | The Sandbar settings give the Canny thresholds and kernel |
| test_generate_file_pairs | Images are paired with their masks; overlays and unpaired files are skipped |
| test_load_errors | A missing image or mask is reported |
| test_small_mask_is_resized_to_the_image | A smaller mask is resized to the image |
| test_internal_edge_found_and_mask_boundary_excluded | Every operator finds the internal edge and ignores the mask boundary; statistics match |
| test_no_erosion_keeps_the_mask_boundary | Without erosion the mask boundary counts as an edge |
| test_flat_region_has_no_edges | A flat region has no edges |
| test_empty_mask_gives_zero_stats | An empty mask gives zero statistics |
| test_unknown_operator | An unknown edge operator is an error |
| test_overlay_dims_outside_and_marks_edges_yellow | The overlay dims outside the mask and marks edges yellow |
| test_fit_to_pads_and_crops | Edge maps are padded or cropped to the image size |
| test_poc_composite | The composite draws the red boundary over clustered regions; it needs run() first |

## test_save_utils.py

Tests `Save_Utils.py`: GRIME AI's standard folders, recipe folder overrides and the settings file. Runs in a temporary GRIME-AI folder.

| Test | What it checks |
| --- | --- |
| test_standard_folders_are_created | The user, Settings, Models, Artifacts and PhenoCam folders are found and created |
| test_settings_folder_created_on_construction | The Settings folder is created when Save_Utils starts |
| test_output_folders_default_location | Composite slice, video and GIF folders default to the GRIME-AI folder |
| test_output_folders_follow_active_recipe | Composite slice, video and GIF folders follow the active recipe |
| test_recipe_folder_that_cannot_be_created_names_the_recipe | A recipe folder that cannot be created gives an error naming the recipe |
| test_default_folder_that_cannot_be_created_names_the_default | A default folder that cannot be created gives an error naming the default |
| test_recipe_override_reads_app_config | Recipe folders are read from the app config; blank values are ignored |
| test_recipe_override_failure_returns_none | A config read error means no recipe folder |
| test_create_segmented_images_folder | The Segmented_Images folder is created inside the given folder |
| test_save_settings_writes_cfg | The settings file is written with its ROI and FilePaths sections |
| test_read_config_file | The settings file can be read back |
| test_save_then_read_settings | Settings written by saveSettings read back with both sections |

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

## test_seasonal_only.py

Tests `ml_core/seasonal_only.py`: keeping only images from selected seasons, using real USGS names.

| Test | What it checks |
| --- | --- |
| test_is_selected_season | Images are matched to meteorological and astronomical seasons; unparseable names never match |
| test_full_paths_are_accepted | Full paths work as well as file names |
| test_filter_seasons_only_partitions | Images are split into kept and excluded for several seasons |
| test_filter_season_only_single_season | The single-season version gives the same split |
| test_unparseable_names_are_excluded | Names without a USGS date are excluded |

## test_segformer_inference_engine.py

Tests `ml_core/segformer_inference_engine.py`: loading a trained SegFormer checkpoint (full fine-tune or LoRA, saved or older settings, classes, backbone, threshold) and every way a model file is refused, segmenting one image (mask, probability maps, panel, components, error map, flip TTA) and a folder (order, selected images, copies, counts, unreadable images skipped and listed, cancel, the COCO file, several folders). A tiny real SegFormer stands in for the pretrained download.

| Test | What it checks |
| --- | --- |
| test_load_full_fine_tune | A full fine-tune loads with its saved threshold and the backbone it was trained with |
| test_load_lora_with_saved_config | A LoRA checkpoint written by training loads every trained layer |
| test_older_lora_checkpoint_without_flag_or_settings | Older LoRA checkpoints are recognized and loaded with the earlier settings |
| test_classes_from_the_classifier_and_caller_threshold | Classes come from the classifier when not saved; a given threshold is kept |
| test_refused_model_files | Missing, unreadable, non-SegFormer, inconsistent, one-class, unknown-backbone and unmatched files are refused with a clear message |
| test_classes_unknown | A file with no class count and no classifier is refused |
| test_weights_that_do_not_fit | Weights of the wrong shape are refused |
| test_base_model_cannot_be_loaded | A base model that cannot be loaded or downloaded is reported |
| test_segment_image_outputs | Overlay, mask, probability maps, panel and components are saved at the image's size |
| test_segment_image_without_extras | Only the overlay is saved when the other outputs are off |
| test_error_map_at_image_size | The error map compares the ground truth at the image's size; missing or unreadable ground truth is skipped |
| test_unreadable_image | An unreadable image is reported |
| test_flip_tta_averages_two_passes | Flip TTA runs the model on the image and its mirror |
| test_folder_run | A folder is segmented in sorted order with copies, counts, progress and predictions.json |
| test_unreadable_images_are_skipped_and_listed | Unreadable images are skipped and listed in skipped_images.csv and the rest segmented; a later run with none removes the old list |
| test_unreadable_image_found_by_opencv | An image OpenCV cannot read is skipped and listed; segmenting it on its own raises an error |
| test_folder_options | Selected images, no copies, another folder and category names from text or none |
| test_cancel_and_empty_folder | Cancel stops the run; an empty folder writes no COCO file |
| test_output_folder_that_cannot_be_made | An output folder that cannot be made is reported |

## test_segformer_trainer.py

Tests `ml_core/segformer_trainer.py`: augmentation, loss selection, metrics, the overlay policy, checkpoint ranking, the checks before training, and full training runs on the CPU (checkpoints, metrics log, overlays, graphs and report, early stopping, cancel and failures). The model is a very small SegFormer with random weights, built in place of the download.

| Test | What it checks |
| --- | --- |
| test_build_model_sets_two_classes | The chosen backbone is loaded and given two classes |
| test_build_model_rejects_unknown_backbone | A backbone other than b0 to b5 is refused |
| test_build_model_download_failure | A model that cannot be downloaded gives a clear error |
| test_loss_names | Loss names, including the GUI wording, map to their parts; unknown names use CE + Dice |
| test_compute_loss_sums_parts_and_uses_target_class_for_dice | The loss parts are added; Dice uses the target class |
| test_iou_and_precision_recall | IoU, precision, recall and F1 match hand-worked values |
| test_overlay_policy | Overlays are written every epoch, every N epochs plus the last, or the last only |
| test_augmentation_off_returns_the_same_pixels | With augmentation off, the image and mask are unchanged |
| test_flips_move_image_and_mask_together | Flips move the image and mask together |
| test_rotation_keeps_mask_labels_whole | Rotation keeps mask labels whole and image values in range |
| test_preflight_needs_gpu | Training without a GPU is refused |
| test_preflight_turns_amp_off_and_makes_output_folder | Mixed precision is turned off where unsupported and the output folder is made |
| test_preflight_errors | No output folder or no training category is refused |
| test_preflight_output_folder_cannot_be_made | An output folder that cannot be made is reported |
| test_checkpoints_keep_the_best_by_validation_loss | Only the best checkpoints by validation loss are kept, named by rank, with the threshold saved |
| test_final_and_unranked_checkpoint_names | Final and unranked checkpoints are named by epoch and learning rate |
| test_full_training_run | A full run writes checkpoints, the metrics log, overlays, graphs and report, and leaves deterministic mode as it was |
| test_training_images_stay_normalized | Training images reach the model normalized, as in validation and inference |
| test_lr_scheduler_and_overlays_every_epoch | The LR scheduler runs and overlays are written every epoch |
| test_early_stopping | Early stopping ends training and overlays are still written |
| test_cancel_before_first_epoch | Cancelling before the first epoch saves nothing |
| test_cancel_during_validation | Cancelling during validation stops and overlays are still written |
| test_non_finite_loss_stops_training | A NaN loss stops training with a clear error |
| test_unexpected_error_is_reported_with_epoch | An unexpected error is reported with its epoch |
| test_report_failure_keeps_checkpoints | If the report fails, the checkpoints are kept and the error says so |
| test_too_few_images_for_validation | Too few images for a validation set is a clear error |
| test_unknown_category | A category not in the annotations is a clear error |
| test_model_without_target_class | A model with no target class is refused |
| test_evaluate_with_perfect_predictions | Perfect predictions give accuracy, IoU, Dice and F1 of 1 |
| test_evaluate_with_no_images | An empty validation set is a clear error |

## test_segment_images_tab.py

Tests `dialogs/ML_image_processing/segment_images_tab.py`: the Segment Images tab. Opening with or without saved settings, the settings written back, image folders (flat and recursive), the Segment button, the model's categories and metadata, the category the model was trained on, the ROI feature and sensor options, segment seasons, the metadata panel toggle and dark mode.

| Test | What it checks |
| --- | --- |
| test_opens_without_saved_settings | With no site_config.json the tab opens from the template |
| test_loads_saved_settings | Saved model, folders, output folder, options, seasons and blob mode fill the tab |
| test_model_path_for_each_model | The model path shown is the one for the saved model type |
| test_blob_filter_mode_loaded | Each saved blob filter mode selects its button; unknown modes select Mahalanobis |
| test_output_folder_from_recipe | An output folder set by a recipe is used when none is saved |
| test_opening_keeps_the_saved_settings | Opening the tab leaves site_config.json unchanged |
| test_changes_make_no_backup_copies | Control changes save the settings without a backup copy per change |
| test_values_written | The model, folders, run-dated output path, blob mode, seasons and categories are saved |
| test_model_and_blob_values | Each model and blob filter button saves its value |
| test_no_model_selected | With no model selected the model keys are saved empty |
| test_add_remove_and_clear_folders | Folders are added once, counted, removed and cleared |
| test_recursive_add_skips_prediction_folders | Recursive add finds folders with images and skips prediction output folders |
| test_counting_and_collecting_missing_or_recursive_folders | Recursive folders are counted through; missing folders count none |
| test_segment_button_needs_model_folder_output_and_category | Segment needs a model, a folder, an output folder and a selected category |
| test_older_model_can_segment | A model without categories can be segmented, as water |
| test_segment_uses_the_category_ids | Segmenting uses each category's ID from the model and saves the selection |
| test_segment_without_a_category_selected | Segmenting with no category selected is refused |
| test_normalize_labels | Category lists, dicts, strings and other forms are read from checkpoints |
| test_target_names_and_ids | The trained category is read from names, IDs, dicts and lists |
| test_model_categories_and_trained_category | The model's categories are listed and its trained categories selected |
| test_category_ids_stored_on_rows | Each listed category keeps its ID |
| test_unreadable_model_shows_placeholders | A model that cannot be read shows the older-model rows and a warning |
| test_numpy_values_in_checkpoint | Checkpoints with numpy values load |
| test_metadata_with_mahalanobis_filter | The metadata table shows each value and the Mahalanobis filter settings |
| test_metadata_filter_sections | Circular, unusable covariance and no filter metadata are shown |
| test_metadata_of_unreadable_file | An unreadable model shows an Error row |
| test_first_show_loads_labels_and_keeps_saved_categories | On first show the model's categories are listed with the saved choice selected |
| test_first_show_without_saved_categories_selects_trained_category | Without a usable saved choice the trained category is selected |
| test_choose_model_file | Picking a model file lists its categories; a cancelled pick changes nothing |
| test_choose_output_folder | The picked output folder is saved with forward slashes |
| test_yolo_without_ultralytics | YOLO without ultralytics reverts to SAM2; TTA and the blob filter follow the model |
| test_feature_export_and_sensor_options | Feature export requires saved masks; the sensor options open with the first images folder |
| test_sensor_setting_not_saved_is_reported | A sensor setting that cannot be saved is logged |
| test_segment_seasons | Seasons move between the lists in order, with All Seasons when none are chosen |
| test_metadata_panel_toggle | The toggle button hides and shows the metadata panel |
| test_dark_mode_and_back | Dark styles are applied and removed; check boxes stay non-bold |
| test_toggle_messages | Option toggles and a missing model path are logged |

## test_sensor_data_options_dlg.py

Tests `dialogs/ML_image_processing/SensorDataOptionsDlg.py`: where the NWIS sensor file comes from and how close in time a reading must be. Restoring the saved options, auto-detect, Browse, Help, OK, Cancel, and the chooser for several sensor files.

| Test | What it checks |
| --- | --- |
| test_defaults | Auto-detect on, automatic time difference, file field off |
| test_saved_options_restored | Saved options are restored |
| test_saved_blanks | Blank saved values read as empty and automatic |
| test_what_auto_detect_found | Auto-detect says what it found beside the images folder |
| test_browse | Browse fills the file; a cancelled Browse changes nothing |
| test_help | Help explains the options |
| test_ok_saves | OK saves the options and keeps other settings |
| test_ok_needs_a_file_when_auto_detect_is_off | With auto-detect off, OK needs an existing file |
| test_save_that_fails_is_reported | A save that fails is reported and the dialog stays open |
| test_cancel | Cancel saves nothing |
| test_file_chooser | The chooser lists the files newest first; double-click picks one |
| test_files_listed_newest_first | Sensor CSV files are listed newest first |

## test_sensor_image_correlator.py

Tests `SensorImageCorrelator.py`: matching USGS HIVIS image times to NWIS sensor readings, time zones, tolerance, match status, gaps and the CSV/XLSX report. Uses small sensor files written by the tests; no network access.

| Test | What it checks |
| --- | --- |
| test_scan_images_parses_utc_and_skips_others | Image times are read from file names; other files and bad names are skipped |
| test_scan_images_recursive | Subfolders are searched only when asked |
| test_scan_images_missing_folder | A missing image folder gives no images |
| test_sensor_times_converted_to_utc | Sensor times in UTC, CDT, CST, EDT and AKST convert to UTC |
| test_unknown_time_zone_treated_as_utc_and_reported | An unknown time zone is treated as UTC and reported |
| test_unparseable_sensor_rows_dropped_and_counted | Rows with bad times are dropped and counted |
| test_sensor_rows_sorted_and_parameter_columns_found | Sensor rows are sorted by time and value columns are found |
| test_sensor_file_without_datetime_column | A file without a datetime column is rejected |
| test_raw_rdb_file_drops_format_row_and_names_parameters | A raw NWIS RDB file is read and its columns are named from its header |
| test_reformatted_csv_takes_names_from_sibling_rdb | A CSV takes column names from an RDB file beside it |
| test_water_data_api_csv_columns | The CSV GRIME AI writes from the USGS Water Data API is read |
| test_parse_rdb_descriptions_skips_header_line | RDB parameter descriptions are read; the header line and a missing file give none |
| test_detect_interval_is_median_spacing | The sampling interval is the median spacing |
| test_detect_interval_ignores_repeated_times | Repeated times do not shrink the interval to zero |
| test_detect_interval_needs_two_distinct_times | Fewer than two distinct times give no interval |
| test_nearest_returns_signed_offset | The nearest time and its signed offset are found |
| test_find_gaps_reports_missing_samples | Gaps longer than 1.5 intervals are reported with the number of missing samples |
| test_correlate_report | Match status, offsets, summary counts, tolerance and gaps in the CSV and XLSX |
| test_correlate_highlights_rows_by_status | Partial and unmatched rows are highlighted in the XLSX |
| test_correlate_explicit_tolerance | A tolerance given by the user is used |
| test_correlate_progress_errors_are_ignored | An error in the progress callback does not stop the report |
| test_correlate_with_nothing_raises | No images and no sensor rows is an error |
| test_correlate_with_sensor_header_only | A sensor file with no rows reports every image as No sensor data |
| test_correlate_with_duplicate_images_in_subfolders | The same images in two subfolders are matched without error |
| test_sensor_values_for_images_keeps_order | Sensor values come back in image order, with No timestamp for unnamed images |
| test_sensor_values_for_images_partial_and_empty | Partial and empty readings are labeled |

## test_sensor_roi_analysis.py

Tests `SensorROIAnalysis.py`: ROI water area against NWIS sensor parameters, statistics with known answers, the narrative, sheet names and the Excel report.

| Test | What it checks |
| --- | --- |
| test_stage_statistics_are_exact_for_a_linear_relationship | Area exactly linear in stage gives r = 1 and the right slope and sensitivity |
| test_discharge_power_law_is_recovered_by_log_log_fit | Curved discharge gives Spearman 1 and the discharge notes |
| test_pure_power_law_exponent | The power-law exponent is recovered |
| test_insufficient_data | Too few or constant values give no statistics |
| test_limb_and_half_correlations_need_ten_pairs | Rising/falling and low/high correlations need 10 pairs |
| test_saturation_is_narrated | A much stronger low-range relationship is described as saturation |
| test_hysteresis_is_narrated_for_discharge_only | Hysteresis is described for discharge only |
| test_temperature_note | Temperature is described as seasonal, not hydraulic |
| test_timestamps_from_capture_columns_then_sensor_time_then_order | Times come from capture date and time, then sensor time, then row order |
| test_feature_columns_exclude_sensors_area_and_bookkeeping | Only measured ROI features are correlated |
| test_sheet_title | Sheet names are legal Excel names of at most 31 characters |
| test_sheet_titles_are_unique | Repeated sheet names are numbered |
| test_write_report_workbook | The workbook has the assessment, one sheet per parameter with charts, and the ROI Features sheet |
| test_discharge_matching_stage_is_noted | Discharge that adds nothing beyond stage is noted |
| test_write_report_finds_area_column_and_writes_pngs | Another area column is found and the PNG figures are written |
| test_write_report_errors | A missing area column or no sensor columns is an error |

## test_site_config_editor.py

Tests the Site Config Editor window in `utils/site_config_manager.py`: loading parameters, grayed-out settings, the root folder scan, moving folders, canonical-dataset colors, the training label, Save and Save As checks, and opening the editor. Runs offscreen with set answers for message boxes and file pickers. Datasets are small generated folders.

| Test | What it checks |
| --- | --- |
| test_editor_class_built_once | The editor class is built once |
| test_opens_empty_without_a_config | With no config the editor opens empty with every parameter |
| test_opens_settings_config_by_default | The Settings folder site_config.json opens by default |
| test_load_fills_widgets | Every kind of parameter is shown from the file; unknown choices fall back to the first |
| test_missing_keys_show_app_defaults | Missing parameters show the app's defaults |
| test_missing_keys_without_app_defaults | Without app defaults missing parameters show minimums or blanks |
| test_unreadable_config | An unreadable config gives an error and loads nothing |
| test_open_button | Open loads the chosen file; cancel changes nothing |
| test_dependent_settings_gray_out | Overlay interval, LR scheduler and LoRA settings gray out when they do not apply |
| test_widget_ranges_follow_training_tab | Spin box limits and decimals match the Training tab |
| test_scan_lists_valid_folders_and_reports_incomplete | Scanning lists valid folders and reports incomplete ones |
| test_tree_rows_show_count_and_labels | Each folder shows its image count and labels |
| test_scan_without_root | Scanning without a root asks for one |
| test_scan_missing_folder | A missing root gives an error and restores the cursor |
| test_scan_with_no_datasets | A root without datasets says so |
| test_rescan_keeps_selection | Rescanning keeps the selected folders |
| test_changing_root_asks_to_clear_selection | Changing the root asks whether to clear the selected folders |
| test_root_commit_skips_same_root | The same or a blank root does not rescan |
| test_browse_root | Browse scans the chosen root; cancel changes nothing |
| test_move_keeps_selected_order_and_sorts_available | Selected keeps the user's order; Available stays sorted |
| test_only_dataset_rows_move | Count and label rows do not move |
| test_transfer_buttons | Add, Add All, Remove, Remove All, double-click and Rescan move the folders |
| test_canonical_colors | The canonical folder is starred; subset and conflicting folders and labels are colored, with the status line |
| test_unreadable_canonical_folder | An unreadable canonical annotation file is shown in red |
| test_parse_child_label | Label rows are read as name and ID; other rows are not |
| test_status_tooltip_unknown | An unknown status has no tooltip |
| test_label_list_and_coverage | Training labels list every category with coverage in the status line |
| test_label_kept_and_lost_when_selection_changes | The chosen label is kept while present and noted when gone |
| test_conflicting_ids_listed | Conflicting category IDs are listed |
| test_missing_from_many_folders_is_shortened | Long lists of folders are shortened in the status line |
| test_load_restores_folder_lists_and_label | The root, folder lists and training label are restored from the config |
| test_save_writes_parameters_and_datasets | Save writes the parameters, folder lists, training label and Path section, keeps other keys and the line endings |
| test_save_blank_text_fields_keep_old_values | Blank learning rate and minimum LR keep the saved values |
| test_save_rejects_bad_numbers | Text in a number field stops the save |
| test_save_rejects_bad_split | A split over 100% stops the save |
| test_save_warns_with_nothing_selected | No selected folders asks before saving |
| test_save_warns_without_label | No training label asks before saving |
| test_save_warns_on_missing_annotation_files | Selected folders without an annotation file are listed before saving |
| test_missing_annotation_list_is_shortened | A long list of missing annotation files is shortened |
| test_save_write_failure | A failed write gives an error |
| test_save_without_file_goes_to_save_as | Save with no file goes to Save As, which adds .json |
| test_save_as_from_loaded_file | Save As writes a copy under the new name |
| test_save_failure_shows_no_saved_message | A refused save shows no Saved message |
| test_gui_flag_opens_editor | --gui opens the editor on the given config |
| test_no_arguments_opens_editor | Running with no arguments opens the editor |
| test_float_list_helpers | Learning rate lists are read and shown |

## test_site_config_manager.py

Tests `utils/site_config_manager.py`: the site config editor's core and command line. Datasets are small generated folders. The editor window is tested in test_site_config_editor.py.

| Test | What it checks |
| --- | --- |
| test_tables_are_consistent | Every parameter has a label, and every choice parameter has its choices |
| test_str2bool | True and false words are read as booleans |
| test_str2bool_rejects_other_text | Other words are rejected |
| test_misc_helpers | Flag names, labels, choices and learning-rate lists convert correctly |
| test_validate_split_accepts | Splits that sum to 100% or less are accepted |
| test_validate_split_rejects | Negative splits or splits over 100% are rejected |
| test_load_and_write_keep_line_endings | Config files keep their line endings and non-ASCII text |
| test_check_training_folder_valid | A complete dataset folder is valid; extra images are listed |
| test_check_training_folder_missing_and_orphans | Missing images and orphan annotations make a folder invalid |
| test_check_training_folder_bad_json | Unreadable or malformed annotation files are reported |
| test_check_training_folder_not_a_dataset | Folders without images or an annotation file are not datasets |
| test_check_training_folder_string_image_entries | Image entries given as plain paths are accepted |
| test_scan_training_folders | Every valid dataset under the root is found; incomplete ones are reported |
| test_scan_training_folders_root_itself_is_dot | A dataset at the root itself is listed as "." |
| test_scan_training_folders_errors | A missing root or a system/Conda folder is refused |
| test_describe_incomplete | The incomplete-folder report lists problems and shortens long lists |
| test_folder_details_and_load_categories | Image counts and categories are read; missing or bad files give none |
| test_check_label_consistency | Folders are marked canonical, subset, conflict or unreadable against the first |
| test_check_label_consistency_exact_match | A folder with the same categories as the canonical one matches |
| test_collect_training_labels | Labels from all selected folders are combined, with coverage and conflicts |
| test_parse_label | "id - name" labels are split; malformed ones give none |
| test_training_categories_round_trip | The training category saves and reads back in the Training tab's format |
| test_build_path_section | The Path section lists each selected folder and its annotation file |
| test_default_config_path | The default config is site_config.json in the Settings folder |
| test_cli_missing_config | A missing config file is reported |
| test_cli_show | --show prints the current values |
| test_cli_no_parameters_changes_nothing | No flags leave the file unchanged |
| test_cli_partial_merge | Only the given values change; everything else is kept |
| test_cli_bad_split_writes_nothing | An invalid split is refused and nothing is written |
| test_cli_rejects_bad_choice | A value outside a parameter's choices is refused |
| test_cli_select_all_and_label | --select-all and --label set the folders, training label and Path section |
| test_cli_select_and_deselect_keep_lists_disjoint | Selected and available folders never overlap, and selection order is kept |
| test_cli_select_invalid_folder | Selecting an incomplete folder is refused and nothing is written |
| test_cli_select_without_rescan_checks_disk | A folder is checked on disk when no rescan is asked for |
| test_cli_unknown_label | An unknown training label is refused |
| test_cli_select_without_root | Scanning without an images root is refused |
| test_cli_list_folders | --list-folders shows datasets, the canonical one and incomplete folders |
| test_cli_list_labels | --list-labels shows labels, the current one, consistency and conflicts |
| test_cli_list_needs_root | Listing without an images root or selection is refused |
| test_add_config_subparser | The config subcommand reads the same flags |

## test_splash_screen.py

Tests `SplashScreen.py`: the splash screen, shown by a separate process. Starting it, dismissing it (done file written, the process waited for or stopped, the done file removed), and the splash process itself for each fade mode. The splash process runs for real (offscreen).

| Test | What it checks |
| --- | --- |
| test_show_starts_the_splash_process | Show starts the splash process with the image, version and settings |
| test_dismiss | Dismiss writes the done file, waits for the process and removes the file |
| test_dismiss_stops_a_process_that_does_not_close | A splash that does not close is stopped |
| test_dismiss_survives_errors | Errors while dismissing are ignored |
| test_dismiss_before_show | Dismiss before Show does nothing |
| test_splash_not_shown_when_already_dismissed | A splash dismissed before it starts does not appear |
| test_splash_closes_when_dismissed | The splash closes when dismissed, for each fade mode, with and without a version and message |

## test_texture_and_entropy.py

Tests `Texture.py` and `ROI_Analyzer.py`: texture features (GLCM, Gabor, LBP, wavelet, Fourier, Laws, Haralick) and Shannon entropy on images with known values.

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
| test_glcm_casts_other_gray_types | GLCM accepts gray images of other number types |
| test_lbp_histograms_of_different_images_line_up | LBP histograms have the same bins for every image, for each LBP method |
| test_lbp_accepts_color_image | LBP accepts a color image |
| test_gabor_features | Gabor mean and variance for each frequency and angle |
| test_wavelet_features_by_level | Wavelet detail statistics for each level and band |
| test_fourier_texture_of_color_image | Fourier texture accepts a color image |
| test_laws_features | Laws texture energies, 25 planes |
| test_laws_features_of_a_flat_image_are_zero | A flat image has zero Laws energy instead of NaN |
| test_haralick_features | Haralick features from gray and color images |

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
| test_convert_to_iso_time_invalid_returns_message | An invalid time, or one of the wrong length or form, returns the error message |
| test_source_has_no_invalid_escapes | The source compiles with no invalid escape warnings |

## test_training_params_panel.py

Tests `dialogs/ML_image_processing/training_params_panel.py`: the Advanced / Guided training parameters. Guided widgets that mirror the Advanced ones both ways, the accordion, section summaries, the Guided enable rules, the two-column Advanced form, and installing the panel in the Train Model tab.

| Test | What it checks |
| --- | --- |
| test_mirror_both_ways | Spin boxes, combos, check boxes and text fields copy both ways |
| test_guided_edit_reaches_advanced_handlers | A Guided edit runs the Advanced widget's own handlers |
| test_unsupported_widget | Mirroring an unsupported widget raises TypeError |
| test_accordion_opens_one_section_at_a_time | Opening a section closes the others; summaries are shown |
| test_reflow_only_form_layouts | Form layouts are reflowed into two columns; other layouts are left alone |
| test_install_needs_a_layout_slot | Installing without a layout slot raises RuntimeError |
| test_installed_panel | Every Guided field is mirrored, the GPU row shows the GPU and the blob filter moves into Advanced |
| test_guided_edits_update_advanced_and_summaries | Guided edits change the Advanced widgets, their enabled fields and the summaries |
| test_advanced_edits_update_guided | Advanced edits change the Guided widgets and summaries |
| test_summary_errors_are_ignored | A summary that cannot be built is skipped |
| test_no_gpu_row | No GPU (or a GPU check error) shows that training requires a GPU |

## test_training_tab.py

Tests `dialogs/ML_image_processing/training_tab.py`: the Train Model tab. Checking COCO training folders, scanning the training images root, moving folders between Available and Selected (buttons, double-click, drag and drop, Reset), the label consistency check and its colors, the Train button checks, saving the settings, the model-dependent controls, training splits, hold-out seasons, validation overlays, the LR scheduler, the blob filter radius and the model name.

| Test | What it checks |
| --- | --- |
| test_check_folder_valid | A folder whose JSON lists only images on disk is valid |
| test_check_folder_problems | Missing images and orphan annotations make a folder invalid; unlisted images are warnings |
| test_check_folder_bad_json | Unreadable JSON, a bad images list, missing file names and odd entries are reported |
| test_check_folder_plain_names_and_empty_folder | Plain file names are accepted; an empty folder is not a training set |
| test_png_training_folder_is_valid | A folder of PNG images is a training set |
| test_system_folders_are_not_scanned | System and Conda folders are skipped by name, ignoring case; user folders containing those words are scanned |
| test_tab_loads_saved_settings | Saved parameters, LoRA, splits, seasons and model fill the tab |
| test_old_sam3_setting_opens_as_sam2 | An old SAM3 setting opens as SAM2; an old config's training split is derived |
| test_no_gpu_disables_train | Without a GPU the Train button stays disabled |
| test_guided_panel_installed | Advanced and Guided tabs are installed; Guided opens first when there is no model name |
| test_scan_lists_valid_folders_and_reports_problems | Scanning lists valid folders with image counts and labels, and reports incomplete ones |
| test_scan_messages | An empty path is skipped; a missing folder and no valid sets are reported |
| test_system_root_is_refused_with_a_message | A system folder chosen as the root is refused with a message |
| test_changing_root_asks_about_selected_folders | Changing the root asks whether to clear the selected folders |
| test_browse | Browsing sets and scans the folder, saves it and tells the main window |
| test_cancelled_browse_keeps_the_folder | A cancelled browse keeps the folder |
| test_move_right_and_left | Folders move both ways and the label list follows the selection |
| test_child_rows_do_not_move | Label and count rows cannot be moved |
| test_double_click_moves_folders | Double-clicking a folder moves it |
| test_each_move_checks_the_selection_once | Each move button click checks the selection once |
| test_reset_returns_selected_folders | Reset returns the selected folders to Available |
| test_drag_and_drop | Dropping folders on Selected moves them; only folder rows are dragged |
| test_drop_through_the_event_filter | Drops reaching the event filter move folders too |
| test_tree_mouse_press_and_title_labels | Only folder rows start a drag; the list titles are shown |
| test_clickable_label_toggles_the_tree | The title label expands and collapses the tree |
| test_consistency_states_and_colors | Folders are marked reference, matching, missing categories, conflicting or unreadable, with colors |
| test_unreadable_gold_marks_every_folder | An unreadable reference folder marks every folder unreadable |
| test_validate_button | Validate reports no folders, all clear, missing categories or conflicts |
| test_unreadable_folder_in_validation_message | Unreadable folders are listed by Validate |
| test_unreadable_annotation_file_adds_no_labels | An annotation file that can no longer be read adds no labels |
| test_train_checks_required_settings | Train lists every missing or conflicting setting |
| test_yolo_needs_base_weights | YOLO needs base weights; installed weights are listed; the label choice is hidden |
| test_changing_yolo_weights_before_choosing_folders | Changing the YOLO weights before choosing folders saves the settings |
| test_yolo_without_ultralytics_reverts_to_sam2 | YOLO without ultralytics reverts to SAM2 with a warning |
| test_train | Train runs, asks about missing categories, or is blocked by conflicts; the settings are backed up and saved |
| test_collected_settings | Learning rates, LoRA, folders and model are collected |
| test_selected_training_label | The training label is read from the list; a choice is saved |
| test_lora_follows_the_model | LoRA settings are enabled for SegFormer only, and their fields with Use LoRA |
| test_linked_splits | Linked splits always add to 100 |
| test_unlinked_splits_are_capped | Unlinked splits are capped at 100 with a warning; linking again restores the complement |
| test_holdout_seasons | Hold-out seasons move both ways in season order |
| test_overlay_mode_and_scheduler | Overlay modes, the interval field, scheduler fields and the minimum LR fallback |
| test_reload_from_config | Reloading from a config fills the parameters |
| test_model_name_saved_without_losing_other_settings | Saving the model name keeps the other settings |
| test_model_name_saved_when_settings_file_is_gone | The model name is saved when site_config.json is missing or damaged |
| test_blob_radius_pixels_and_fraction | The blob radius converts between pixels and a fraction of the first image's diagonal |
| test_saved_blob_radius_shown_in_pixels | A saved blob radius fraction is shown in pixels |
| test_blob_radius_after_training | After training the computed or manual radius is saved to the checkpoints |

## test_triage_calibrate_dlg.py

Tests `dialogs/triage/TriageCalibrateDlg.py`: the triage calibration dialog. The focus region image browser, drawing and clearing the focus region, the warning about overwriting a calibration, the folder checks, running the calibration in the background, showing its results, saving them only on Apply and Close, and Cancel or closing while a calibration runs. The calibrator is a stand-in.

| Test | What it checks |
| --- | --- |
| test_without_triage_folder | No folder, or a folder without images, is shown in the image panel |
| test_browse_images | Images are browsed in order with their names and positions; an unreadable image is reported |
| test_focus_region_saved_cleared_and_restored | The focus region is saved with the folder, restored and cleared |
| test_overwrite_warning | An existing calibration is warned about; No closes the dialog |
| test_unreadable_settings_are_treated_as_empty | Unreadable settings are treated as none |
| test_run_button_needs_good_and_one_other_folder | Run needs the Good folder and a Blurry or Exposure folder |
| test_run_refused_for_bad_folders | Missing folders and folders without images are listed and nothing runs |
| test_calibration_results_shown_then_saved_on_apply | Results are shown; Apply saves them with the FFT calibration and folder, removes old FFT settings and sends the result |
| test_calibration_not_saved_without_apply | A calibration closed without Apply is not saved |
| test_fft_blur_results | FFT blur shows Not run, Not calibrated or Overlap; on Apply an unusable calibration drops the old one |
| test_color_imbalance_threshold_choice | The computed color imbalance threshold is used or the current one kept, and saved on Apply |
| test_failed_calibration | A failed calibration is reported and nothing is saved or applied |
| test_calibrator_error_is_reported | An error in the calibrator is reported |
| test_cancel_while_running_discards_the_result | Cancel during a calibration discards its result |
| test_settings_that_cannot_be_written | Settings that cannot be read or written are logged |
| test_dialog_deleted_while_calibration_runs | Deleting the dialog during a calibration leaves the thread running to its end |

## test_triage_calibrator.py

Tests `dialogs/triage/TriageCalibrator.py`: triage thresholds chosen from labeled Good, Blurry, Exposure and Color Imbalance folders, checked on synthetic images that the chosen thresholds must separate, and the FFT blur calibration triage uses.

| Test | What it checks |
| --- | --- |
| test_result_defaults_and_dict | Default thresholds and the saved settings |
| test_calibration_separates_the_labeled_folders | Calibrated thresholds separate every labeled folder, and triage gives the same answers |
| test_missing_good_images | No Good images is reported |
| test_missing_blurry_and_exposure_images | No Blurry or Exposure images is reported |
| test_only_exposure_keeps_default_blur_threshold | With only Exposure images, the blur threshold keeps its default |
| test_load_images_skips_other_and_unreadable_files | Other and unreadable files are skipped |
| test_blur_search_picks_a_separating_threshold | The blur search finds a threshold between sharp and blurry |
| test_brightness_search | The brightness search finds limits between good and badly exposed |
| test_color_imbalance_search_handles_black_images | The color imbalance search handles all-black images |
| test_report_ignores_callback_errors | A failing progress callback does not stop calibration |
| test_fft_blur_calibration_used_by_triage | The FFT blur cutoff and bounds from the Good and Blurry images are used by triage and flag the blurry images |
| test_fft_calibration_records_the_focus_region | The FFT calibration records the resize and focus region it was made with |
| test_fft_blur_not_calibrated_when_not_separable | Good and Blurry images that cannot be told apart give no FFT calibration and a note why |
| test_no_fft_calibration_without_blurry_images | Without Blurry images there is no FFT calibration |

## test_triage_options_dlg.py

Tests `dialogs/triage/TriageOptionsDlg.py`: the triage options dialog. The blur and brightness sliders with their text fields, the saved calibration, color imbalance and exposure settings, the focus region checkbox, applying a calibration, the reference image, and the values the main window reads. The calibration dialog is a stand-in.

| Test | What it checks |
| --- | --- |
| test_defaults_and_ranges | Slider ranges, synced fields and the brightness swatches |
| test_laplacian_controls_follow_checkbox | The blur controls are enabled only when blur is checked |
| test_text_fields_set_sliders | Typed values set the sliders, clamped to range; invalid text is put back |
| test_too_dark_stays_below_too_bright | Too dark stays below Too bright |
| test_saved_settings_restored_without_saving | Saved thresholds, color imbalance, exposure and focus region are restored without being saved again |
| test_no_saved_settings | Missing or unreadable settings leave the defaults |
| test_unreadable_saved_value_is_reported | A saved value that cannot be used is logged |
| test_color_imbalance_and_exposure_saved | Color imbalance and exposure settings are saved as fractions |
| test_settings_that_cannot_be_saved | Settings that cannot be saved are logged |
| test_focus_region_folder_check | A focus region made for another folder is warned about |
| test_focus_region_check_without_saved_folder | No saved folder or settings gives no warning |
| test_focus_region_checkbox_state_is_saved | Use Focus Region is saved checked or unchecked |
| test_focus_region_disabled_without_a_region | Use Focus Region is disabled without a saved region |
| test_calibration_dialog | Calibrate opens with the folder, applies the result and refreshes the focus region checkbox |
| test_reference_image_and_getters | The reference image and the options the main window reads |
| test_fft_calibration | The saved FFT calibration is returned |

## test_usgs_downloads.py

Tests `usgs/usgs_service.py`: USGS image downloads with a faked network.

| Test | What it checks |
| --- | --- |
| test_downloads_every_image_without_cancel | All images download and a gap report is written |
| test_downloads_run_in_parallel | Images download in parallel, up to the number of workers, with no partial files left |
| test_cancel_mid_download_stops_at_next_image | With one download at a time, cancel stops before the next image |
| test_cancel_lets_running_downloads_finish | Cancel starts no new downloads; those already running finish |
| test_cancel_before_first_image_downloads_nothing | Cancel before starting downloads nothing |
| test_gap_report_written_after_cancel | The gap report is still written after a cancel |
| test_existing_images_are_skipped_and_not_counted | Files already on disk are skipped and not counted |
| test_failed_image_counted_as_missing | A failed download is counted as missing |
| test_progress_reported_for_each_image | Progress is reported once before the first download, then as each image finishes |
| test_progress_and_cancel_run_on_the_calling_thread | Progress and cancel checks run on the calling thread only |
| test_download_images_uses_cached_list_and_honors_cancel | The cached image list is reused and cancel is honored |

## test_usgs_hivis.py

Tests `usgs/usgs_client.py` and `usgs/usgs_hivis.py`: the GUI-facing USGS wrappers. Camera info lines, hidden cameras, pixmaps, the time-zone-aware image count and its cache, downloads and error messages. Uses real saved server responses; no network access. Runs in a temporary GRIME-AI folder.

| Test | What it checks |
| --- | --- |
| test_client_camera_info_lines | Camera info is listed line by line; an unknown camera gives only its ID |
| test_client_hidden_cameras | Hidden cameras are left out unless shown |
| test_client_passes_key_and_endpoint | The API key and endpoint reach the USGS service |
| test_client_latest_pixmap | The latest image becomes a pixmap; a missing image gives its error code |
| test_client_midday_image_and_pixmap | The midday image uses the camera's time zone; unreadable image data gives 404 |
| test_client_parameters_use_camera_nwis_id | NWIS parameters are looked up with the camera's NWIS ID |
| test_hivis_loads_cameras | Cameras load on start; hidden cameras can be shown or hidden |
| test_hivis_unreachable_shows_message | An unreachable USGS server shows an error message |
| test_hivis_camera_info_tracks_ids | Selecting a camera stores its camera ID, NWIS ID and name |
| test_image_count_converts_local_window_to_utc | A local time window, widened by 30 seconds on each side, is converted to UTC for the request, and the images inside it are counted |
| test_image_count_whole_day | A 00:00 to 00:00 window counts every image of the day |
| test_image_count_includes_image_on_the_end_hour | An image taken seconds after the end hour is counted |
| test_image_count_cache | The image list is cached for the same site, dates and times only, and can be cleared |
| test_image_count_sends_api_key | The API key is sent with the image list request |
| test_image_count_empty_list_shows_message | No images shows a message and clears the cache |
| test_image_count_bad_json_shows_message | A non-JSON response shows an API error message |
| test_image_count_http_error_not_retried | An HTTP error is not retried and shows an API error message |
| test_image_count_retries_network_errors | Network and DNS errors are retried 3 times, then a message is shown |
| test_image_count_skips_unparseable_names | File names without a readable time are skipped |
| test_download_images_uses_cache | Downloads reuse the cached image list without a new request |
| test_download_images_cache_miss_recounts | Downloads request the image list when it is not cached |
| test_download_images_failure_shows_message | A failed download shows a message |
| test_fetch_stage_and_discharge | Stage and discharge files are returned; a connection error shows a message |
| test_build_image_datetime_filter | The date-time filter is padded by 30 seconds on each side |
| test_legacy_wrappers | fetchListOfImages and reformat_file pass through to the USGS service |

## test_usgs_service.py

Tests `usgs/usgs_service.py`: camera list, hidden cameras, image dates, image lists, midday image, NWIS parameters and stage/discharge files. Uses real saved server responses; no network access. Runs in a temporary GRIME-AI folder.

| Test | What it checks |
| --- | --- |
| test_defaults_to_new_endpoint_without_key | The current NIMS endpoint is used, with no key header when no key is set |
| test_key_and_endpoint_setters | The API key header and endpoint can be set |
| test_fetch_cameras_real_list | The camera list loads from the current endpoint |
| test_hidden_cameras | Cameras marked hidden, or missing the flag, are handled correctly |
| test_retired_or_empty_endpoint_uses_nims | A saved retired or empty endpoint is replaced by the NIMS endpoint |
| test_fetch_cameras_uses_only_the_nims_endpoint | The camera list is requested from the NIMS endpoint only, with a timeout |
| test_fetch_cameras_all_fail_returns_empty | No camera list gives an empty list |
| test_camera_info | Camera details are returned by camera ID |
| test_image_date_range_real | The first and last image dates are read from the S3 listings |
| test_image_date_range_listing_fails | A failed listing gives no date range |
| test_to_date | Dates and date-times convert to dates |
| test_to_time | Times and date-times convert to times |
| test_build_hivis_urls_and_count | Per-day request URLs are built and images counted |
| test_build_image_datetime_filter_pads_30_seconds | The date-time filter is padded by 30 seconds on each side |
| test_build_hivis_command | The listFiles request URL is built from dates and times given as text or objects |
| test_collect_image_names_from_real_list | Image names are collected from a real listFiles response |
| test_image_count | Images are counted over a date and time range |
| test_fetch_list_of_images_retries_connection_errors | Connection errors are retried |
| test_fetch_list_of_images_does_not_retry_http_errors | HTTP errors are not retried |
| test_fetch_list_of_images_gives_up_after_three | Requests stop after 3 failed tries |
| test_latest_image | The newest image is downloaded |
| test_latest_image_downloads_once | The newest image is downloaded once, with a timeout |
| test_midday_image_finds_real_noon_image | The image closest to local noon is found |
| test_midday_image_falls_back_to_newest | The newest image is used when there is no noon image |
| test_get_available_parameters_real | A site's instantaneous parameters are listed from the USGS Water Data API, sorted by code |
| test_get_available_parameters_without_id_or_on_error | No NWIS ID or an error gives no parameters |
| test_water_data_sends_api_key_and_follows_pages | Water Data requests send the API key and follow every page |
| test_water_data_retries_server_errors_only | Server errors and 429 are retried; other HTTP errors are not |
| test_reformat_file_real_rdb | An NWIS RDB file is converted to CSV, keeping the site number's leading zero |
| test_fetch_stage_and_discharge | A local day of sensor readings is saved as JSON and as a CSV with one row per UTC time, a value and a qualifier column per series, and blanks where a series has no reading |
| test_sensor_csv_reads_in_sensor_image_correlator | SensorImageCorrelator matches images to the new sensor CSV |
| test_sensor_table_names_series_of_one_parameter | Several series of one parameter get distinct column names; approval and qualifier codes are written |
| test_download_file_failure_leaves_no_partial_image | A downloaded image is written whole; a failed download leaves no file |
| test_write_gap_report_never_raises | Writing the gap report never raises an error |

## test_vegetation_indices.py

Tests `vegetation_indices.py`: all 39 greenness indices on solid-color images with known answers, checked against their published formulas.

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
| test_reference_table_covers_every_index | Every index has a reference value |
| test_every_index_matches_its_formula | All 39 indices match their published formulas |
| test_every_index_is_independent_of_image_size | No index depends on image or ROI size |
| test_vndvi_is_higher_for_greener_pixels | vNDVI is positive and higher for greener pixels |
| test_inside_pixel_strip_gives_same_value_as_patch | The inside-pixel strip used for polygon ROIs gives the same values as the patch |
| test_empty_image_records_failure_value | An empty image records -999 |
| test_unknown_index_name_is_returned_unchanged | An unknown index name is left unchanged |
| test_greenness_index_accessors | GreennessIndex stores and returns its name and value |

## test_video.py

Tests `Video.py`: video and GIF creation from an image folder, frame count, image order, centering of smaller images, and the messages shown for problems. Runs in a temporary GRIME-AI folder.

| Test | What it checks |
| --- | --- |
| test_canvas_is_the_largest_width_and_height | The canvas is the largest width and height |
| test_center_on_canvas | Smaller frames are centered with the border color |
| test_gif_time_estimate | The GIF time estimate |
| test_create_video | The video has every image, in order, with smaller images centered |
| test_video_problems_are_reported | A missing or empty folder is reported |
| test_unreadable_image_is_reported | An unreadable image is reported |
| test_gif_writer_worker | GIF frames are written, centered, with progress |
| test_gif_writer_error_is_reported | A GIF write error is reported |
| test_finalize_estimator_ticks | The finishing progress ticks |
| test_create_gif | The GIF is created from every image |
| test_gif_problems_are_reported | A missing or empty folder is reported |

## test_visualization.py

Tests `utils/Visualization.py`: SAM2 mask drawing helpers and mask-to-polygon conversion, on masks with known outlines and holes.

| Test | What it checks |
| --- | --- |
| test_polygon_of_a_square | A square mask gives its outline |
| test_holes_are_kept_with_reversed_point_order | Holes are kept as their own polygons |
| test_small_or_empty_regions_are_dropped | Small and empty regions are dropped |
| test_show_mask | Masks are drawn with and without borders |
| test_points_and_box | Positive and negative points and the box are drawn |
| test_show_masks_saves_the_picture | The picture is saved and closed |

## test_window_utils.py

Tests `utils/window_utils.py`: placing the main window inside the usable screen area. Centering, shrinking a window that is too big, pinning one that cannot shrink, keeping the position, the guessed top panel, the screen lookup, the placement guard, Reset Window Layout, and deleted windows. The screen is a stand-in with a set size and work area.

| Test | What it checks |
| --- | --- |
| test_rect_text | Rectangles are logged as WxH+X+Y |
| test_small_window_centered | A small window's frame, title bar included, is centered in the work area |
| test_large_window_shrunk_to_fit | A window too big for the work area is shrunk to fit inside the margins |
| test_window_that_cannot_shrink_pinned_top_left | A window that cannot shrink is pinned to the top left and logged |
| test_position_kept_when_not_centering | The position is kept when not centering, pulled back inside when needed |
| test_no_work_area_assumes_a_top_panel | With no published work area a top panel is assumed |
| test_no_window | No window is logged and ignored |
| test_deleted_window_is_ignored | A deleted window is ignored |
| test_screen_lookup | The window's screen is found, with fallbacks |
| test_minimum_size_hint_unavailable | A window without a minimum size hint is still placed |
| test_guard_places_now_and_on_screen_changes | The guard places the window now and again when the screen changes |
| test_guard_without_a_screen | The guard without a screen places the window once |
| test_guard_signals_unavailable | Screen signals that cannot be connected are logged |
| test_reset_window_layout | Reset Window Layout un-maximizes, sizes to 85% of the work area and centers |
| test_reset_caps_the_size | Reset caps the size at 1600 x 1000 |
| test_reset_when_maximized_state_is_unknown | Reset works when the maximized state cannot be read |

## test_yolo_inference_engine.py

Tests `ml_core/yolo_inference_engine.py`: loading a trained YOLO checkpoint and its best.pt, turning detections into one mask with confidence and class maps, segmenting a folder (selected categories, per-class masks, cancel, the counts returned to the dispatcher), and the saved overlay, mask, heatmaps, panel, components and COCO file. Ultralytics is a stand-in whose detections are set by each test.

| Test | What it checks |
| --- | --- |
| test_load | The checkpoint, best.pt, categories and output folder are loaded |
| test_best_pt_from_checkpoint_path | best.pt is found from the path stored in the checkpoint |
| test_categories_rebuilt_from_class_names | Categories are rebuilt from the class names when the list is empty |
| test_load_errors | A missing checkpoint or missing best.pt is reported |
| test_not_a_grime_checkpoint | A checkpoint not made by GRIME AI is refused |
| test_ultralytics_not_installed | Without ultralytics the install command is given |
| test_overlapping_detections_go_to_the_higher_score | Where detections overlap, the class with the higher score wins |
| test_image_without_detections | An image with no detections gives an empty mask |
| test_missing_image | A missing image is reported |
| test_folder_outputs_and_counts | Every output is saved, images are read in sorted order, the counts are returned and the progress wheel stays open |
| test_only_selected_category_is_kept | Only the selected category is kept in the mask |
| test_category_index_without_mapping | Without a category mapping the category order is used |
| test_unknown_category_keeps_all_classes | An unknown category keeps every class |
| test_no_detection_writes_a_panel_only | An image with no detection gets a panel only and counts as not found |
| test_bad_images_skipped_and_failed_inference_counted | Unreadable images are skipped and listed; failed inference is counted as not found |
| test_cancel | The cancel check or a closed progress wheel stops the run |
| test_heatmap_of_a_flat_map | A flat confidence map is saved as a heatmap |

## test_yolo_trainer.py

Tests `ml_core/yolo_trainer.py`: COCO polygons to YOLO labels, the YOLO dataset layout, settings, training one or more learning rates in the background thread, results.csv, validation pixel statistics and overlays, the checkpoint, graphs and report, cancel and errors. Ultralytics is a stand-in; when the real package is installed, one test checks the layout with Ultralytics' own label-path rule.

| Test | What it checks |
| --- | --- |
| test_polygon_to_yolo | Polygons are scaled to 0 to 1 and clamped; odd, short and empty polygons are handled |
| test_label_files_from_coco | One label file per image; unknown categories and missing images are skipped; image size is read when missing |
| test_dataset_layout_lets_ultralytics_find_every_label | Images sit under images/ and labels under labels/ so Ultralytics finds every label; images are hard links |
| test_images_are_copied_when_a_link_is_not_possible | Images are copied when a hard link is not possible |
| test_dataset_from_two_folders_keeps_first_of_same_name | Images with the same name in two folders are used once; a missing annotation file is skipped |
| test_dataset_without_images | No images is a clear error and leaves no staging folder |
| test_real_ultralytics_finds_the_labels | With ultralytics installed, its own rule finds every label |
| test_settings | Settings are read and the validation split is kept between 10% and 40% |
| test_training_two_learning_rates | Each learning rate trains on the dataset, gets its own checkpoint, overlays, graphs and report; the dataset folder is removed afterwards |
| test_cancel_stops_remaining_learning_rates | Closing the wheel stops training, skips the remaining learning rates and removes the dataset folder |
| test_worker_stop_request_reaches_ultralytics | A stop request reaches the Ultralytics trainer |
| test_worker_marks_stop_at_epoch_end | The worker reports epochs and batches and stops at the end of the epoch |
| test_training_error_is_reported | A training error is reported and no checkpoint is saved |
| test_base_weights_missing | Missing base weights are a clear error and the dataset folder is removed |
| test_base_weights_by_full_path | Base weights given by full path are used |
| test_ultralytics_not_installed | Without ultralytics, training stops with an install message |
| test_nothing_to_train | No folders or no categories stops with a message |
| test_results_csv_with_box_columns | results.csv is read with box columns when mask columns are missing |
| test_no_graphs_without_epochs | No epochs means no graphs |
| test_categories_merge | Categories are merged; conflicts, bad entries and unreadable files are skipped |

## test_zoomable_image_view.py

Tests `utils/zoomable_image_view.py`: the zoomable image view used by the ROI Analyzer and the Sandbar Analyzer, and ViewLink, which keeps views together. Runs offscreen.

| Test | What it checks |
| --- | --- |
| test_array_to_pixmap_rgb_and_rgba | RGB and RGBA arrays become pixmaps of the same size |
| test_new_view_has_no_image_and_ignores_zoom | With no image, zooming does nothing |
| test_image_fits_the_view | A new image fits the view |
| test_wheel_zooms_by_the_step_and_double_click_fits | The wheel zooms in and out by the zoom step; double-click fits again |
| test_zoom_step_is_a_parameter | The zoom step is set when the view is made |
| test_new_image_keeps_the_zoom_once_zoomed | After zooming, a new image keeps the zoom |
| test_follows_resizes_until_zoomed | The image refits on resize until the user zooms |
| test_clear_and_none_pixmap | The image can be cleared |
| test_view_link_follows_while_linked | Linked views zoom, pan and fit together; unlinked they move apart; linking again lines them up |
| test_scrolling_before_zoom_does_not_move_linked_views | Scrolling a view that is not zoomed does not move the others |
