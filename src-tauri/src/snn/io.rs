use super::central_complex::CentralComplex;
use super::connectome::FlyConnectome;
use super::types::*;
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;

const SNN_MAGIC: &[u8; 8] = b"CHSSNN01";
const SNN_VERSION: u32 = 2;

pub struct BrainIO;

impl BrainIO {
    pub fn save_to_file(connectome: &FlyConnectome, path: &Path) -> Result<(), String> {
        let file = File::create(path).map_err(|e| {
            format!(
                "{}: {e}",
                crate::i18n::tr(
                    "Failed to create file",
                    "Не удалось создать файл",
                    "Не вдалося створити файл",
                )
            )
        })?;
        let mut writer = BufWriter::new(file);

        // 1. Header
        writer.write_all(SNN_MAGIC).map_err(|e| e.to_string())?;
        writer.write_all(&SNN_VERSION.to_le_bytes()).map_err(|e| e.to_string())?;
        writer.write_all(&(TOTAL_KENYON_CELLS as u32).to_le_bytes()).map_err(|e| e.to_string())?;
        writer.write_all(&connectome.generation.to_le_bytes()).map_err(|e| e.to_string())?;
        writer.write_all(&connectome.games_played.to_le_bytes()).map_err(|e| e.to_string())?;

        // 2. Kenyon Cells & Policy Motor Projections
        for cell in &connectome.kenyon_cells {
            writer.write_all(&cell.threshold.to_le_bytes()).map_err(|e| e.to_string())?;
            writer.write_all(&[cell.motor_source, cell.motor_target]).map_err(|e| e.to_string())?;
            writer.write_all(&cell.motor_weight.to_le_bytes()).map_err(|e| e.to_string())?;
            for claw in &cell.claws {
                writer.write_all(&claw.feature_idx.to_le_bytes()).map_err(|e| e.to_string())?;
                writer.write_all(&claw.weight.to_le_bytes()).map_err(|e| e.to_string())?;
            }
        }

        // 3. Value MBON
        writer.write_all(&connectome.eval_mbon.bias.to_le_bytes()).map_err(|e| e.to_string())?;
        for &w in &connectome.eval_mbon.weights {
            writer.write_all(&w.to_le_bytes()).map_err(|e| e.to_string())?;
        }

        // 4. Central Complex (CX) Weights
        writer.write_all(&connectome.central_complex.king_attack_weight.to_le_bytes()).map_err(|e| e.to_string())?;
        writer.write_all(&connectome.central_complex.mobility_weight.to_le_bytes()).map_err(|e| e.to_string())?;
        writer.write_all(&connectome.central_complex.center_weight.to_le_bytes()).map_err(|e| e.to_string())?;
        writer.write_all(&connectome.central_complex.safety_weight.to_le_bytes()).map_err(|e| e.to_string())?;

        writer.flush().map_err(|e| e.to_string())?;
        let inner = writer.into_inner().map_err(|e| e.to_string())?;
        inner.sync_all().map_err(|e| e.to_string())?;
        Ok(())
    }

    pub fn load_from_file(path: &Path) -> Result<FlyConnectome, String> {
        let file = File::open(path).map_err(|e| {
            format!(
                "{}: {e}",
                crate::i18n::tr(
                    "Failed to open file",
                    "Не удалось открыть файл",
                    "Не вдалося відкрити файл",
                )
            )
        })?;
        let mut reader = BufReader::new(file);
        Self::load_from_reader(&mut reader)
    }

    pub fn load_from_reader<R: Read>(reader: &mut R) -> Result<FlyConnectome, String> {

        let mut magic = [0u8; 8];
        reader.read_exact(&mut magic).map_err(|e| e.to_string())?;
        if &magic != SNN_MAGIC {
            return Err(crate::i18n::tr(
                "Invalid SNN magic header",
                "Неверный заголовок файла SNN",
                "Неправильний заголовок файлу SNN",
            )
            .to_string());
        }

        let mut u32_buf = [0u8; 4];
        let mut u64_buf = [0u8; 8];

        reader.read_exact(&mut u32_buf).map_err(|e| e.to_string())?;
        let version = u32::from_le_bytes(u32_buf);
        if version != 1 && version != 2 {
            return Err(match crate::i18n::current_lang() {
                crate::i18n::AppLang::En => format!("Unsupported SNN version: {version}"),
                crate::i18n::AppLang::Ru => format!("Неподдерживаемая версия SNN: {version}"),
                crate::i18n::AppLang::Uk => format!("Непідтримувана версія SNN: {version}"),
            });
        }

        reader.read_exact(&mut u32_buf).map_err(|e| e.to_string())?;
        let cell_count = u32::from_le_bytes(u32_buf) as usize;
        if cell_count != TOTAL_KENYON_CELLS {
            return Err(match crate::i18n::current_lang() {
                crate::i18n::AppLang::En => {
                    format!("Cell count mismatch: expected {TOTAL_KENYON_CELLS}, found {cell_count}")
                }
                crate::i18n::AppLang::Ru => format!(
                    "Несовпадение числа нейронов: ожидалось {TOTAL_KENYON_CELLS}, найдено {cell_count}"
                ),
                crate::i18n::AppLang::Uk => format!(
                    "Невідповідність кількості нейронів: очікувалося {TOTAL_KENYON_CELLS}, знайдено {cell_count}"
                ),
            });
        }

        reader.read_exact(&mut u64_buf).map_err(|e| e.to_string())?;
        let generation = u64::from_le_bytes(u64_buf);

        reader.read_exact(&mut u64_buf).map_err(|e| e.to_string())?;
        let games_played = u64::from_le_bytes(u64_buf);

        let mut kenyon_cells = Vec::with_capacity(TOTAL_KENYON_CELLS);
        let mut f32_buf = [0u8; 4];
        let mut u16_buf = [0u8; 2];
        let mut u8_pair = [0u8; 2];

        for i in 0..TOTAL_KENYON_CELLS {
            reader.read_exact(&mut f32_buf).map_err(|e| e.to_string())?;
            let threshold = f32::from_le_bytes(f32_buf);

            let (motor_source, motor_target, motor_weight) = if version >= 2 {
                reader.read_exact(&mut u8_pair).map_err(|e| e.to_string())?;
                reader.read_exact(&mut f32_buf).map_err(|e| e.to_string())?;
                (u8_pair[0], u8_pair[1], f32::from_le_bytes(f32_buf))
            } else {
                ((i % 64) as u8, ((i * 7 + 13) % 64) as u8, 0.0f32)
            };

            let mut claws = [SynapseClaw {
                feature_idx: 0,
                weight: 0.0,
            }; CLAWS_PER_KC];

            for c in 0..CLAWS_PER_KC {
                reader.read_exact(&mut u16_buf).map_err(|e| e.to_string())?;
                let feat_idx = u16::from_le_bytes(u16_buf);
                reader.read_exact(&mut f32_buf).map_err(|e| e.to_string())?;
                let weight = f32::from_le_bytes(f32_buf);

                claws[c] = SynapseClaw {
                    feature_idx: feat_idx,
                    weight,
                    };
            }

            kenyon_cells.push(KenyonCell {
                claws,
                threshold,
                fire_rate: BCM_TARGET_RATE,
                bcm_last_ply: 0,
                motor_source,
                motor_target,
                motor_weight,
            });
        }

        reader.read_exact(&mut f32_buf).map_err(|e| e.to_string())?;
        let bias = f32::from_le_bytes(f32_buf);

        let mut weights = Vec::with_capacity(TOTAL_KENYON_CELLS);
        for _ in 0..TOTAL_KENYON_CELLS {
            reader.read_exact(&mut f32_buf).map_err(|e| e.to_string())?;
            weights.push(f32::from_le_bytes(f32_buf));
        }

        let central_complex = if version >= 2 {
            reader.read_exact(&mut f32_buf).map_err(|e| e.to_string())?;
            let kw = f32::from_le_bytes(f32_buf);
            reader.read_exact(&mut f32_buf).map_err(|e| e.to_string())?;
            let mw = f32::from_le_bytes(f32_buf);
            reader.read_exact(&mut f32_buf).map_err(|e| e.to_string())?;
            let cw = f32::from_le_bytes(f32_buf);
            reader.read_exact(&mut f32_buf).map_err(|e| e.to_string())?;
            let sw = f32::from_le_bytes(f32_buf);
            CentralComplex {
                king_attack_weight: kw,
                mobility_weight: mw,
                center_weight: cw,
                safety_weight: sw,
                ring_neurons: crate::snn::central_complex::RingNeurons::default(),
                opening_memory: crate::snn::OpeningRingMemory::new(),
            }
        } else {
            CentralComplex::new()
        };

        Ok(FlyConnectome {
            kenyon_cells,
            eval_mbon: MBONNeuron {
                name: "MBON_Eval".to_string(),
                weights,
                bias,
            },
            central_complex,
            dopamine: 0.0,
            octopamine: 0.0,
            pam_dopamine: 0.0,
            ppl1_dopamine: 0.0,
            generation,
            games_played,
            bcm_ply: 0,
            // Loaded from disk; nothing is cached yet, but a non-zero start
            // keeps it distinct from a freshly-seeded brain's version 1.
            weights_version: 7,
        })
    }

    /// Load the shipped pre-distilled connectome on first run, falling back to
    /// [`Self::create_default_pretrained_brain`] if embedded bytes cannot be parsed.
    pub fn load_bundled_or_default_brain() -> FlyConnectome {
        const BUNDLED_BRAIN: &[u8] =
            include_bytes!("../../../trained_brains/fly_brain_1m_80pct.snn");
        let mut cursor = std::io::Cursor::new(BUNDLED_BRAIN);
        Self::load_from_reader(&mut cursor).unwrap_or_else(|err| {
            crate::desktop::log_event(&format!(
                "Failed to load bundled pretrained brain, using fresh baseline: {err}"
            ));
            Self::create_default_pretrained_brain()
        })
    }

    /// Create default intelligent brain with positional awareness, CX, and motor priors
    pub fn create_default_pretrained_brain() -> FlyConnectome {
        Self::pretrain(FlyConnectome::new_random())
    }

    /// Reproducible counterpart of [`Self::create_default_pretrained_brain`],
    /// used by the regression suite so that evaluation assertions are stable.
    pub fn create_default_pretrained_brain_seeded(seed: u64) -> FlyConnectome {
        Self::pretrain(FlyConnectome::new_seeded(seed))
    }

    fn pretrain(mut brain: FlyConnectome) -> FlyConnectome {

        // Give positive weights to center squares (d4, e4, d5, e5), development squares, and king safety
        let center_squares = [27, 28, 35, 36, 18, 19, 20, 21, 42, 43, 44, 45];
        for cell in brain.kenyon_cells.iter_mut() {
            for claw in &mut cell.claws {
                let sq = (claw.feature_idx % 64) as usize;
                let piece_type_idx = (claw.feature_idx / 64) % 6;

                // Incentivize knights & bishops in the center / forward
                if center_squares.contains(&sq) && (piece_type_idx == 1 || piece_type_idx == 2) {
                    claw.weight += 0.4;
                }
                // Incentivize pawns in center
                if center_squares.contains(&sq) && piece_type_idx == 0 {
                    claw.weight += 0.3;
                }
            }

            // Train default opening motor instincts (e2->e4: 12->28, d2->d4: 11->27, g1->f3: 6->21, b1->c3: 1->18)
            let is_default_motor = match (cell.motor_source, cell.motor_target) {
                (12, 28) | (11, 27) | (6, 21) | (1, 18) => true,
                _ => false,
            };
            if is_default_motor {
                cell.motor_weight += 0.35;
            }
            // Keep MBON weights symmetrically balanced at baseline
        }

        // The claws and motor head were rewritten from their seeded values, so
        // any cached copy of the pre-pretrained brain is now stale.
        brain.bump_weights();

        brain
    }
}
