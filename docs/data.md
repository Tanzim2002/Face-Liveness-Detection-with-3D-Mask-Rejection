# WMCA protocol audit

## Scope

Idiap describes 1,941 recordings from 72 subjects. The published Grandtest experiment excludes 46 wig and 216 makeup presentations, leaving 1,679. It uses 565 training, 557 development and 557 evaluation recordings. Code names development “validation” and evaluation “test”.

## How the manifest is built

1. Read the [Grandtest metadata](https://github.com/liuajian/CASIA-FAS-Dataset/blob/a80d13caf691aed753a7acd4ebf3258fc83d302c/IDIAP_WMCA/WMCA_Grandtest.txt) in the CASIA-FAS-Dataset repository. Validate the hash, file stem, client ID, binary label and unique recording key.
2. Use seven [leave-one-attack-out lists](https://github.com/liuajian/CASIA-FAS-Dataset/tree/a80d13caf691aed753a7acd4ebf3258fc83d302c/IDIAP_WMCA/protocol) only to recover attack families. Each test list contains the same 347 live recordings with flag 0 plus a unique attack family with flag 1. Determine the family from the unique published category size in Idiap Table 1.3. Check that the attack lists are disjoint and together cover exactly the 1,332 attacks. The coarse type digit in a filename alone cannot identify every mask.
3. Keep the Grandtest partition for every entry. The auxiliary files never assign splits. The joined labels are derived metadata. Recheck them against Idiap's accompanying documentation before relying on them for final numbers.
4. Compute per-split counts against Table 1.4. Run pairwise set-intersection checks on all client IDs, including presented mask identities. Save the manifest locally, with one row per presentation.

| Auxiliary list | Derived family | Total |
|---|---|---:|
| p2@1 | Fake head | 122 |
| p2@2 | Flexible mask | 379 |
| p2@3 | Glasses | 75 |
| p2@4 | Paper mask | 71 |
| p2@5 | Print | 200 |
| p2@6 | Replay | 348 |
| p2@7 | Rigid mask | 137 |

## Identity and mask definitions

All three pairwise intersections of the presented client IDs are empty. There are 35, 34 and 34 distinct client codes, respectively, including attack instruments. There are 24 distinct live client IDs in each split. A presenter is a person holding or wearing an instrument and may differ from the client identity depicted. Excluding the placeholder 000, 60 presenter codes overlap between train and validation, 62 between train and test and 61 between validation and test. The published split separates presented identities. It does not separate all operators.

The proposed 3D-mask definition includes rigid and flexible masks. It excludes paper masks, fake heads and glasses from that subset. These are still attacks in the binary task. Under this definition 186 of 442 test attacks are 3D masks. The remaining 256 form the non-mask comparison pool. Preserve separate counts for every attack family. The data summary is independent of any thresholds or model errors.

## Local files

| Column | Meaning |
|---|---|
| recording | Unique HDF5 stem for matching across lists |
| path | Relative protocol path without extension |
| split | train, validation or test |
| client_id | Presented identity or instrument ID, padded to three digits |
| presenter_id | Operator ID or 000, preserved separately |
| y | 1 for live and 0 for attack |
| kind | Live or one of the seven presentation attack categories |
| is_3d_mask | 1 for the selected rigid and flexible mask subset |

Open the manifest as text in a spreadsheet to preserve leading zeroes. The preprocessed RGB reader supports per-frame HDF5 groups named Frame_N with an array dataset in CHW or HWC layout. It selects the midpoint of each of eight equal time bins by default. This frame count is a project preparation choice. Idiap's reference experiment sampled 50 frames. Adjust the number with `--frames` before training and document that decision.

## Sources

- [Idiap, WMCA descriptions and tables 1.3–1.4](https://www.idiap.ch/en/dataset/wide-multi-channel-presentation-attack-wmca/)
- [George et al., WMCA data release, Zenodo](https://doi.org/10.34777/8zdh-v182). Access requires a non-commercial research agreement.
- [George et al., Biometric Face Presentation Attack Detection with Multi-Channel Convolutional Neural Network](https://publications.idiap.ch/index.php/publications/show/4077)
- [Liu et al., CASIA-FAS-Dataset, pinned WMCA protocol metadata](https://github.com/liuajian/CASIA-FAS-Dataset/tree/a80d13caf691aed753a7acd4ebf3258fc83d302c/IDIAP_WMCA). The manifests in that repository contain file paths and labels. Obtain all RGB data from Idiap.
- [InstructFLIP WMCA preprocessing](https://github.com/kunkunlin1221/InstructFLIP/blob/2b3b5d592cb0e15a30ad9d1bcb8e8acc0204270c/data_preprocess/rgb/wmca.py) and [DADM WMCA preprocessing](https://github.com/yjyddq/DADM/blob/03eca6b47b7c79b50d04e13b3035f7fe8b8438c6/data_preprocess/wmca_preprocess.py) describe the RGB HDF5 layout used to design the reader.
