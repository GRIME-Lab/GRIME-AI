# GRIME AI Test Catalog

Dec 3, 2026 · @You

GRIME AI has 12 test scripts with 229 test cases, counting each parameter set as a case: 213 pass and 16 are expected failures that pin known bugs.

## How to read this catalog

- **Location:** every script is in `tests/grime_ai/`. Shared fixtures are in `tests/conftest.py`.
- **Run all tests:** `python -m pytest tests` from the repo root, with the venv active.
- **Run one script:** `python -m pytest tests/grime_ai/<script>.py`
- **Run one test:** `python -m pytest tests/grime_ai/<script>.py::<test name>`
- **Cases:** a test marked (P) runs once per parameter set, so one test can be several cases.
- **Known bug:** the test is marked `xfail(strict=True)`. It is reported as an expected failure until the bug is fixed, then reports XPASS. Remove the mark at that point.
- **Network:** no test uses the network. Downloads and services are replaced with fakes; images are generated in a temporary folder.

## test\_coco\_generator.py

Tests `coco_generator.py` (CocoGenerator): COCO annotation generation from image and mask pairs.

| Test | What it checks | Status |
| --- | --- | --- |
| test\_extract\_annotations\_square | A square mask produces the expected annotation | Pass |
| test\_annotation\_ids\_are\_sequential | Annotation IDs are numbered in sequence | Pass |
| test\_generate\_instances\_json\_from\_pairs | An instances JSON file is written from image and mask pairs | Pass |
| test\_no\_pairs\_writes\_nothing | No file is written when there are no pairs | Pass |

## test\_exif\_data.py

Tests `exifData.py` (EXIFData): reading EXIF date and time from small generated JPEG and PNG files.

| Test | What it checks | Status |
| --- | --- | --- |
| test\_extract\_datetime\_from\_exif | DateTimeOriginal is returned as a date and a time | Pass |
| test\_extract\_datetime\_jpeg\_without\_date\_defaults\_to\_epoch | A JPEG with no date returns 1970-01-01 00:00:00 | Pass |
| test\_extract\_datetime\_png\_defaults\_to\_epoch | A PNG (no EXIF) returns 1970-01-01 00:00:00 | Pass |
| test\_get\_original\_datetime | get\_original\_datetime returns the raw EXIF date string | Pass |
| test\_get\_original\_datetime\_missing\_raises | get\_original\_datetime raises KeyError when the date is missing | Pass |
| test\_extract\_exif\_data\_collects\_tags | extractEXIFData collects the filename, header and tags | Pass |
| test\_pil\_get\_exif\_decodes\_tag\_names | PIL\_get\_exif turns numeric tag IDs into names | Pass |

## test\_fft\_utils.py

Tests `utils/fft_utils.py`: FFT utilities used for blur triage and texture features.

| Test | What it checks | Status |
| --- | --- | --- |
| test\_spectrum\_rejects\_color\_image | The spectrum function refuses a color image | Pass |
| test\_spectrum\_has\_zero\_dc | The DC term of the spectrum is zero | Pass |
| test\_blur\_score\_of\_flat\_image\_is\_zero | A flat image scores 0 | Pass |
| test\_blur\_score\_is\_between\_zero\_and\_one | Blur scores stay between 0 and 1 | Pass |
| test\_blurred\_image\_scores\_lower\_than\_sharp | A blurred image scores lower than the sharp original | Pass |
| test\_blur\_score\_independent\_of\_brightness\_scaling | Scaling brightness does not change the score | Pass |
| test\_radial\_profile\_length | The radial profile has the expected length | Pass |
| test\_ring\_power\_scores\_match\_direct\_score | Scoring from ring powers equals the direct score at that frequency | Pass |
| test\_flag\_blurry\_flags\_outliers | Blurry outliers in a set are flagged | Pass |
| test\_choose\_cutoff\_falls\_back\_with\_too\_few\_images | The cutoff falls back to the default when there are too few images | Pass |

## test\_gap\_report.py

Tests `reporting/gap_report.py`: timestamp parsing, capture cadence and missing-image detection for downloads.

| Test | What it checks | Status |
| --- | --- | --- |
| test\_parse\_timestamp\_formats (P) | Each supported filename timestamp format parses | Pass |
| test\_parse\_timestamp\_rejects\_unrecognized\_name | An unrecognized filename is rejected | Pass |
| test\_resolve\_usgs\_tz (P) | USGS time zones resolve correctly | Pass |
| test\_analyze\_finds\_missing\_slots | A missing hourly capture is found (12:00 on day 2 of 3) | Pass |
| test\_analyze\_reports\_missing\_day | A missing day is reported | Pass |
| test\_analyze\_absorbs\_clock\_jitter | Captures a few seconds off schedule still land in their slots | Pass |
| test\_analyze\_rejects\_folder\_without\_timestamps | A folder with no timestamped files is rejected | Pass |

## test\_green\_image\_generator.py

Tests `GreenImageGenerator.py` against `vegetation_indices.py`: greenness edge-case test images and their expected values.

| Test | What it checks | Status |
| --- | --- | --- |
| test\_every\_case\_is\_generated | Every edge case produces an image | Pass |
| test\_image\_modes\_and\_sizes | Images have the expected color modes and sizes | Pass |
| test\_expected\_values\_match\_get\_greenness | The spreadsheet's expected GCC, NDVI and RGI equal what GRIME AI computes | Pass |
| test\_reference\_color\_detects\_red\_blue\_swap | Reading the reference color in BGR order changes NDVI and RGI | Pass |
| test\_expected\_indices (P) | Each case's indices equal the expected values | Pass |

## test\_image\_organizer.py

Tests `image_organizer.py`: metadata reading, file naming, renaming, the CSV log and revert, on generated images.

| Test | What it checks | Status |
| --- | --- | --- |
| test\_xp\_round\_trip | Windows XP text fields encode and decode back unchanged | Pass |
| test\_decode\_xp\_types (P) | XP decoding handles bytes lists, strings and bad types | Pass |
| test\_parse\_xmp\_for\_fields | XMP title, subject, comments, tags and rights are read | Pass |
| test\_parse\_xmp\_bad\_xml\_returns\_empty\_fields | Broken XMP returns empty fields | Pass |
| test\_read\_xmp\_chunks | The XMP block is found in a file, or None when absent | Pass |
| test\_read\_image\_metadata | Date, title, tags, copyright and site information are read from EXIF | Pass |
| test\_read\_image\_metadata\_no\_exif | An image without EXIF returns empty values | Pass |
| test\_iter\_images\_filters\_and\_recurses | Only image files are listed, with and without subfolders | Pass |
| test\_scan\_for\_datetime\_presence | Images are split into dated and undated | Pass |
| test\_scan\_for\_datetime\_presence\_missing\_folder | A missing folder raises FileNotFoundError | Pass |
| test\_move\_files\_to\_subfolder\_avoids\_overwrite | Undated files move to *NoDateTaken* without overwriting | Pass |
| test\_estimate\_minute\_collision\_count | Same-minute collisions are counted | Pass |
| test\_make\_filename (P) | New names follow date, time, site and seconds settings | Pass |
| test\_choose\_dt\_prefers\_metadata\_then\_mtime | The EXIF date is used, else the file modified time | Pass |
| test\_suffix\_helpers | Resolution and counter suffixes are added correctly | Pass |
| test\_get\_image\_size\_safe | Image size is read, or (0, 0) when unreadable | Pass |
| test\_safe\_rename | A file already at its name is unchanged; a taken name gets \_001 | Pass |
| test\_excel\_hyperlink\_escapes\_quotes | Excel HYPERLINK formulas escape quotes | Pass |
| test\_compose\_final\_comments (P) | Comments, title and site information combine correctly | Pass |
| test\_collect\_unique\_tags\_case\_insensitive\_sorted | Tags are deduplicated ignoring case and sorted | Pass |
| test\_infer\_exact\_tags\_from\_filename (P) | Animal tags are found in filenames, including real USGS and PhenoCam names | Pass |
| test\_infer\_tags\_white\_tailed\_deer\_spelled\_out | "White-tailed Deer" spelled out in a filename is tagged | Known bug |
| test\_write\_metadata\_fields\_and\_copyright\_and\_keywords | Title, comments, site information, copyright and keywords are written | Pass |
| test\_write\_metadata\_fields\_only\_writes\_given\_fields | Only the fields passed are written | Pass |
| test\_writes\_skip\_png | PNG files are not modified | Pass |
| test\_write\_comments\_and\_clear\_title | Comments are combined and the title is cleared | Pass |
| test\_organize\_images\_renames\_writes\_and\_logs | A full run renames, writes metadata and logs each file's status | Pass |
| test\_organize\_images\_rerun\_reports\_unchanged | A second run reports files as unchanged | Pass |
| test\_organize\_images\_resolution\_suffix\_on\_collision | A name collision adds the resolution suffix | Pass |
| test\_organize\_images\_counter\_increments | Repeated collisions count up \_02, \_03 | Known bug |
| test\_organize\_images\_uses\_mtime\_when\_no\_date | Undated files are named from the modified time | Pass |
| test\_organize\_images\_logs\_moved\_missing | Files moved for having no date are logged | Pass |
| test\_organize\_images\_errors | A missing or empty folder raises an error | Pass |
| test\_organize\_images\_rename\_failure\_is\_logged | A failed rename is logged and the file is left in place | Pass |
| test\_revert\_restores\_original\_names | Revert restores the original names, including subfolders | Pass |
| test\_revert\_conflict\_moves\_aside | A file blocking the original name causes a move to \_revert\_conflicts | Pass |
| test\_revert\_missing\_file\_reported | A missing renamed file is reported | Pass |
| test\_revert\_relative\_names\_fallback | A log without full paths reverts by name | Pass |
| test\_revert\_unreadable\_log | An unreadable log is reported | Pass |
| test\_revert\_leaves\_moved\_no\_date\_rows\_alone | Revert leaves files moved for having no date where they are | Known bug |
| test\_source\_has\_no\_invalid\_escapes | The source compiles with no invalid escape warnings | Known bug |

## test\_image\_quality.py

Tests `ImageQualityCheck.py` (ImageQualityAnalyzer): image-quality triage on synthetic images with known defects.

| Test | What it checks | Status |
| --- | --- | --- |
| test\_nominal\_image | A good image is reported as Nominal | Pass |
| test\_too\_dark | A dark image is flagged Too Dark | Pass |
| test\_too\_light | A bright image is flagged Too Bright | Pass |
| test\_brightness\_of\_uniform\_image | Brightness of a uniform image equals its gray level | Pass |
| test\_low\_contrast | A low-contrast image is flagged | Pass |
| test\_exposure\_clipping\_fraction | The fraction of clipped pixels is measured correctly | Pass |
| test\_laplacian\_flags\_blurred\_image | The Laplacian check flags a blurred image | Pass |
| test\_color\_imbalance | A color imbalance is detected | Pass |
| test\_focus\_roi\_crops\_blur\_region | Blur is measured only inside the focus ROI | Pass |
| test\_fft\_blur\_skipped\_with\_too\_few\_images | FFT blur is skipped when the folder has too few images | Pass |
| test\_fft\_blur\_flags\_blurred\_images\_in\_folder | FFT blur flags the blurred frames in a fixed-camera folder | Pass |

## test\_seasonal\_holdout.py

Tests `ml_core/seasonal_dropout.py`: season assignment and season hold-out filtering for leave-one-season-out validation.

| Test | What it checks | Status |
| --- | --- | --- |
| test\_meteorological\_seasons (P) | Dates map to meteorological seasons | Pass |
| test\_astronomical\_seasons (P) | Dates map to astronomical seasons | Pass |
| test\_extract\_date\_from\_usgs\_filename | The date is read from a USGS filename | Pass |
| test\_unparseable\_filename\_returns\_none (P) | Filenames without a date return None | Pass |
| test\_unparseable\_images\_are\_kept | Images without a date are kept, not dropped | Pass |
| test\_filter\_seasons\_partitions\_by\_season | Images are split into held-out and kept seasons | Pass |

## test\_texture\_and\_entropy.py

Tests `Texture.py` and `ROI_Analyzer.py`: texture features and Shannon entropy on images with known values.

| Test | What it checks | Status |
| --- | --- | --- |
| test\_entropy\_of\_constant\_image\_is\_zero | A constant image has 0 bits of entropy | Pass |
| test\_entropy\_of\_two\_equal\_levels\_is\_one\_bit | Two equal gray levels give 1 bit | Pass |
| test\_entropy\_of\_all\_256\_levels\_is\_eight\_bits | All 256 levels equally give 8 bits | Pass |
| test\_entropy\_of\_empty\_region\_is\_zero | An empty region gives 0 | Pass |
| test\_glcm\_features\_of\_constant\_image | GLCM features of a constant image take their known values | Pass |
| test\_glcm\_contrast\_of\_checkerboard | GLCM contrast of a checkerboard matches the known value | Pass |
| test\_glcm\_accepts\_color\_image | GLCM accepts a color image | Pass |
| test\_lbp\_histogram\_is\_a\_density | The LBP histogram sums to 1 | Pass |
| test\_fourier\_texture\_length | The Fourier texture vector has the expected length | Pass |

## test\_timestamp\_utils.py

Tests `TimeStamp_Utils.py`: date and time extraction from image filenames, including real USGS (Missouri River at Hermann) and PhenoCam names.

| Test | What it checks | Status |
| --- | --- | --- |
| test\_camera\_pattern\_matches (P) | Raspberry Pi, Reconyx and GaugeCam names give the right date and time | Pass |
| test\_camera\_pattern\_uses\_basename\_only | A date in the folder name is ignored | Pass |
| test\_camera\_pattern\_invalid\_date\_returns\_none | An impossible date in a camera name returns None | Pass |
| test\_camera\_pattern\_no\_match (P) | Other formats do not match the camera patterns | Pass |
| test\_extract\_date\_from\_filename (P) | extractDateFromFilename handles PBT, USGS and camera formats | Pass |
| test\_extract\_date\_from\_real\_usgs\_filenames (P) | Real USGS names give the right date and time | Pass |
| test\_extract\_date\_real\_usgs\_with\_folder | A real USGS name parses with its full folder path | Pass |
| test\_extract\_date\_time\_real\_usgs\_filenames (P) | Real USGS names are detected as filename-dated and return ISO date and time | Pass |
| test\_real\_usgs\_filenames\_do\_not\_match\_camera\_patterns | Real USGS names are not mistaken for camera formats | Pass |
| test\_extract\_date\_real\_phenocam\_date (P) | Real PhenoCam names give the right date | Pass |
| test\_extract\_date\_real\_phenocam\_keeps\_time (P) | Real PhenoCam names keep their time in extractDateFromFilename | Known bug |
| test\_extract\_date\_time\_real\_phenocam\_time (P) | Real PhenoCam names give the right time in extractDateTime | Pass |
| test\_extract\_date\_time\_real\_phenocam\_iso\_date (P) | Real PhenoCam dates come back in ISO form (2025-04-15) | Known bug |
| test\_extract\_date\_no\_date\_defaults\_to\_epoch | A name with no date returns 1970-01-01 | Pass |
| test\_extract\_date\_out\_of\_range\_month\_defaults\_to\_epoch | Month 13 returns 1970-01-01 | Pass |
| test\_extract\_date\_neon\_keeps\_time | NEON names keep their time | Known bug |
| test\_extract\_date\_usgs\_format\_1 | USGS format #1 from the code comments parses | Known bug |
| test\_extract\_date\_usgs\_format\_2 | USGS format #2 from the code comments parses | Known bug |
| test\_extract\_date\_impossible\_day\_defaults\_to\_epoch | February 30 returns 1970-01-01 instead of crashing | Known bug |
| test\_detect\_date\_time\_source (P) | Each format is assigned the right source: filename, camera pattern or EXIF | Pass |
| test\_extract\_date\_time (P) | extractDateTime returns ISO date and time for USGS and camera names | Pass |
| test\_extract\_date\_time\_neon\_iso\_date | NEON dates come back in ISO form | Known bug |
| test\_extract\_date\_time\_falls\_back\_to\_exif | Names with no date are read from EXIF | Pass |
| test\_convert\_to\_iso\_time (P) | HHMMSS, HH\_MM\_SS and HH-MM-SS convert to HH:MM:SS | Pass |
| test\_convert\_to\_iso\_time\_invalid\_returns\_message | An invalid time returns the error message | Pass |
| test\_source\_has\_no\_invalid\_escapes | The source compiles with no invalid escape warnings | Known bug |

## test\_usgs\_downloads.py

Tests `usgs/usgs_service.py`: USGS image downloads with a faked network.

| Test | What it checks | Status |
| --- | --- | --- |
| test\_downloads\_every\_image\_without\_cancel | All images download and a gap report is written | Pass |
| test\_cancel\_mid\_download\_stops\_at\_next\_image | Cancel stops before the next image | Pass |
| test\_cancel\_before\_first\_image\_downloads\_nothing | Cancel before starting downloads nothing | Pass |
| test\_gap\_report\_written\_after\_cancel | The gap report is still written after a cancel | Pass |
| test\_existing\_images\_are\_skipped\_and\_not\_counted | Files already on disk are skipped and not counted | Pass |
| test\_failed\_image\_counted\_as\_missing | A failed download is counted as missing | Pass |
| test\_progress\_reported\_for\_each\_image | Progress is reported for every image | Pass |
| test\_download\_images\_uses\_cached\_list\_and\_honors\_cancel | The cached image list is reused and cancel is honored | Pass |

## test\_vegetation\_indices.py

Tests `vegetation_indices.py`: greenness indices on solid-color images with known answers.

| Test | What it checks | Status |
| --- | --- | --- |
| test\_gcc\_solid\_color (P) | GCC of solid colors equals the known value | Pass |
| test\_gcc\_black\_image\_is\_zero | An all-black image gives GCC 0 instead of dividing by zero | Pass |
| test\_gcc\_independent\_of\_image\_size | GCC does not depend on image size | Pass |
| test\_gli\_formula | GLI matches its formula | Pass |
| test\_exg\_formula\_uses\_chromatic\_coordinates | ExG uses chromatic coordinates | Pass |
| test\_vari\_formula | VARI matches its formula | Pass |
| test\_grayscale\_image\_returns\_failure\_value | A grayscale image records -999 instead of crashing | Pass |
| test\_rgba\_image\_ignores\_alpha | The alpha channel is ignored | Pass |
| test\_one\_pixel\_wide\_images (P) | One-pixel-wide images are handled | Pass |
| test\_zero\_denominator\_records\_failure\_value (P) | A zero denominator records -999 | Pass |
| test\_ndvi\_and\_rgi\_reference\_values | NDVI and RGI match reference values | Pass |
