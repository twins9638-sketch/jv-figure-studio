"""JV Figure Studio — 24/7 Cloud & Local Publication-Grade J-V / Boxplot Style Editor.

Features:
- Cloud / Mobile / Desktop ready: Drag-and-drop CSV, Excel (.xlsx/.xls), or folder .zip upload (in-memory only!)
- Local Windows PC mode: Direct folder path loading
- Smart Auto-Classification + Custom Keyword -> Category/Family Mapping Rules
- 6 Built-in Publication Style Presets (Nature, ACS/Joule, OriginPro, Cell, PPT Bold, Grayscale)
- Full interactive style controls + JSON Style/Rule Preset Save & Load
- 1-click 300/600 dpi PNG, editable SVG, PDF, and Excel/CSV summary export
"""
import io
import os
import json
import copy
from typing import Dict, List, Any, Tuple
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

from jv_parser import (
    load_folder_dataset,
    load_uploaded_files,
    apply_keyword_rules,
    apply_clean_filters,
)
from presets import PRESETS, PALETTES
from plotting import (
    render_boxplot_figure,
    render_champion_jv_figure,
    render_all_jv_grid_figure,
    render_rsh_voc_figure,
    fig_to_bytes,
)

DEFAULT_LOCAL_FOLDER = r'g:\내 드라이브\2026\261218 perovskite module test'
HAS_LOCAL_DEFAULT = os.path.isdir(DEFAULT_LOCAL_FOLDER)

st.set_page_config(
    page_title='JV Figure Studio',
    page_icon='📊',
    layout='wide',
    initial_sidebar_state='expanded',
)

st.markdown(
    """
    <style>
    .block-container { padding-top: 1.1rem; padding-bottom: 2rem; }
    .preset-desc { font-size: 0.83rem; color: #475569; margin-top: -0.35rem; margin-bottom: 0.55rem; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner='로컬 폴더 J-V 파일 분석 중...')
def cached_load_folder(folder: str):
    return load_folder_dataset(folder)


@st.cache_data(show_spinner='업로드 파일(CSV / Excel / ZIP) 분석 중...')
def cached_load_uploads(items: Tuple[Tuple[str, bytes], ...]):
    return load_uploaded_files(list(items))


def init_state() -> None:
    if 'style_cfg' not in st.session_state:
        default_p = 'Nature / Science Clean'
        st.session_state['active_preset'] = default_p
        st.session_state['style_cfg'] = copy.deepcopy(PRESETS[default_p])
        st.session_state['style_cfg']['xtick_rotation'] = 0
    if 'keyword_rules' not in st.session_state:
        st.session_state['keyword_rules'] = [
            {'keyword': 'spiro', 'category': 'Ref Spiro', 'family': 'Ref'},
        ]
    if 'custom_family_colors' not in st.session_state:
        st.session_state['custom_family_colors'] = {}


def apply_preset_callback() -> None:
    pname = st.session_state['preset_selector']
    st.session_state['active_preset'] = pname
    new_cfg = copy.deepcopy(PRESETS[pname])
    new_cfg['xtick_rotation'] = st.session_state['style_cfg'].get('xtick_rotation', 0)
    st.session_state['style_cfg'] = new_cfg
    st.session_state['custom_family_colors'] = {}


init_state()

# ==============================================================================
# SIDEBAR: DATA SOURCE + PRESETS + STYLE CONTROLS
# ==============================================================================
with st.sidebar:
    st.title('📊 JV Figure Studio')
    st.caption('Cloud · Mobile · Desktop Publication Style Editor')

    # --- 1. Data Input (Upload or Local Folder) ---
    with st.expander('1. 데이터 불러오기 (업로드 / 로컬)', expanded=True):
        source_options = ['☁️ 파일 / ZIP 업로드 (모바일·외부)', '💻 로컬 폴더 경로 (내 PC)']
        default_src_idx = 1 if HAS_LOCAL_DEFAULT else 0
        data_source = st.radio('입력 방식', source_options, index=default_src_idx)

        df_loaded = pd.DataFrame()
        records_loaded: List[Dict[str, Any]] = []
        auto_groups: List[str] = []

        if data_source.startswith('☁️'):
            uploaded = st.file_uploader(
                'CSV / Excel(.xlsx, .xls) 파일 여러 개 또는 폴더 압축(.zip) 드래그',
                type=['csv', 'xlsx', 'xls', 'zip'],
                accept_multiple_files=True,
                help='파일은 메모리에서만 임시 처리되며 서버에 저장되지 않습니다.',
            )
            if uploaded:
                items_tuple = tuple((f.name, f.getvalue()) for f in uploaded)
                df_loaded, records_loaded, auto_groups = cached_load_uploads(items_tuple)
            else:
                st.info('👆 J-V `.csv` / `.xlsx` 파일들이나 폴더를 `.zip`으로 압축해 올려주세요.')
        else:
            folder_path = st.text_input('로컬 데이터 폴더 경로', value=DEFAULT_LOCAL_FOLDER if HAS_LOCAL_DEFAULT else '')
            if folder_path and os.path.isdir(folder_path):
                df_loaded, records_loaded, auto_groups = cached_load_folder(folder_path)
            elif folder_path:
                st.error('폴더를 찾을 수 없습니다. 클라우드/타 PC에서는 위 "파일 / ZIP 업로드"를 선택하세요.')

    # --- 2. Publication Style Preset ---
    with st.expander('2. 논문 / 저널 스타일 프리셋', expanded=True):
        preset_names = list(PRESETS.keys())
        st.selectbox(
            '내장 Publication Style',
            options=preset_names,
            index=preset_names.index(st.session_state['active_preset']) if st.session_state['active_preset'] in preset_names else 0,
            key='preset_selector',
            on_change=apply_preset_callback,
        )
        active_p = st.session_state['active_preset']
        if active_p in PRESETS:
            st.markdown(f"<div class='preset-desc'>{PRESETS[active_p]['description']}</div>", unsafe_allow_html=True)

        # Save / Load bundle (Style + Keyword Rules)
        bundle_payload = {
            'preset_name': active_p,
            'style_cfg': st.session_state['style_cfg'],
            'custom_family_colors': st.session_state.get('custom_family_colors', {}),
            'keyword_rules': st.session_state.get('keyword_rules', []),
        }
        col_j1, col_j2 = st.columns(2)
        with col_j1:
            st.download_button(
                '💾 스타일+규칙 JSON 저장',
                data=json.dumps(bundle_payload, indent=2, ensure_ascii=False).encode('utf-8'),
                file_name=f"jv_studio_preset_{active_p.lower().replace(' ', '_').replace('/', '_')}.json",
                mime='application/json',
                use_container_width=True,
            )
        with col_j2:
            up_json = st.file_uploader('JSON 불러오기', type=['json'], label_visibility='collapsed')
            if up_json is not None:
                try:
                    loaded = json.load(up_json)
                    if 'style_cfg' in loaded:
                        st.session_state['style_cfg'].update(loaded['style_cfg'])
                        if 'custom_family_colors' in loaded:
                            st.session_state['custom_family_colors'] = loaded['custom_family_colors']
                        if 'keyword_rules' in loaded and isinstance(loaded['keyword_rules'], list):
                            st.session_state['keyword_rules'] = loaded['keyword_rules']
                    else:
                        st.session_state['style_cfg'].update(loaded)
                    st.success('프리셋 적용 완료!')
                except Exception as e:
                    st.error(f'JSON 오류: {e}')

    cfg = st.session_state['style_cfg']

    # --- 3. Typography ---
    with st.expander('3. 폰트 & 글자 크기', expanded=False):
        font_options = ['Arial', 'DejaVu Sans', 'Times New Roman', 'Calibri', 'Malgun Gothic']
        cur_font = cfg.get('font_family', 'Arial')
        cfg['font_family'] = st.selectbox('글꼴 (Font)', font_options, index=font_options.index(cur_font) if cur_font in font_options else 0)
        cfg['bold_labels'] = st.checkbox('축/라벨 Bold 적용', value=bool(cfg.get('bold_labels', True)))
        cfg['title_size'] = st.slider('전체 제목 크기', 10.0, 22.0, float(cfg.get('title_size', 14.0)), 0.5)
        cfg['axis_label_size'] = st.slider('축 라벨 (Y/X) 크기', 8.0, 18.0, float(cfg.get('axis_label_size', 11.5)), 0.5)
        cfg['tick_label_size'] = st.slider('눈금 / X항목 글자 크기', 7.0, 15.0, float(cfg.get('tick_label_size', 9.8)), 0.5)
        cfg['header_size'] = st.slider('상단 그룹 헤더 크기', 7.0, 15.0, float(cfg.get('header_size', 9.0)), 0.5)
        cfg['annot_size'] = st.slider('max/avg 배지 & 주석 크기', 6.0, 13.0, float(cfg.get('annot_size', 8.0)), 0.5)
        cfg['legend_size'] = st.slider('범례 (Legend) 크기', 6.5, 14.0, float(cfg.get('legend_size', 8.5)), 0.5)
        cfg['xtick_rotation'] = st.slider('X축 라벨 회전 각도 (°)', 0, 60, int(cfg.get('xtick_rotation', 0)), 5)

    # --- 4. Frame, Borders & Grid ---
    with st.expander('4. 테두리(Box/Open) · 눈금 · 그리드', expanded=False):
        cfg['boxed_spines'] = st.checkbox('4면 테두리 닫기 (Origin / ACS 박스형)', value=bool(cfg.get('boxed_spines', False)))
        cfg['spine_width'] = st.slider('테두리 선 굵기 (pt)', 0.5, 2.5, float(cfg.get('spine_width', 1.0)), 0.1)
        tdir_opts = ['out', 'in', 'inout']
        cur_td = cfg.get('tick_direction', 'out')
        cfg['tick_direction'] = st.selectbox('눈금 방향', tdir_opts, index=tdir_opts.index(cur_td) if cur_td in tdir_opts else 0)
        cfg['tick_length'] = st.slider('눈금 길이', 2.0, 8.0, float(cfg.get('tick_length', 4.5)), 0.5)
        cfg['minor_ticks'] = st.checkbox('보조 눈금 (Minor ticks) 표시', value=bool(cfg.get('minor_ticks', False)))
        cfg['show_grid'] = st.checkbox('가로 그리드 표시', value=bool(cfg.get('show_grid', True)))
        if cfg['show_grid']:
            cfg['grid_alpha'] = st.slider('그리드 투명도', 0.1, 1.0, float(cfg.get('grid_alpha', 0.5)), 0.05)
            gs_opts = ['--', '-', ':', '-.']
            cur_gs = cfg.get('grid_style', '--')
            cfg['grid_style'] = st.selectbox('그리드 선 스타일', gs_opts, index=gs_opts.index(cur_gs) if cur_gs in gs_opts else 0)

    # --- 5. Boxplot, Markers & Lines ---
    with st.expander('5. 박스 · 데이터 점 · 평균 · 선 굵기', expanded=False):
        cfg['box_width'] = st.slider('박스 너비', 0.25, 0.75, float(cfg.get('box_width', 0.50)), 0.02)
        cfg['box_alpha'] = st.slider('박스 채우기 투명도', 0.05, 0.85, float(cfg.get('box_alpha', 0.30)), 0.05)
        cfg['box_lw'] = st.slider('박스 외곽선 굵기', 0.6, 2.5, float(cfg.get('box_lw', 1.1)), 0.1)
        cfg['median_lw'] = st.slider('중앙값(Median) 선 굵기', 0.8, 3.5, float(cfg.get('median_lw', 1.8)), 0.1)
        cfg['median_color'] = st.color_picker('중앙값 선 색상', value=cfg.get('median_color', '#111827'))
        cfg['whisker_lw'] = st.slider('수염(Whisker) 선 굵기', 0.6, 2.5, float(cfg.get('whisker_lw', 1.1)), 0.1)
        st.divider()
        cfg['show_points'] = st.checkbox('개별 픽셀 점(Jitter) 표시', value=bool(cfg.get('show_points', True)))
        if cfg['show_points']:
            cfg['point_size'] = st.slider('점 크기', 15, 100, int(cfg.get('point_size', 38)), 2)
            cfg['point_jitter'] = st.slider('점 지터 퍼짐 폭', 0.0, 0.25, float(cfg.get('point_jitter', 0.13)), 0.01)
            cfg['point_alpha'] = st.slider('점 투명도', 0.3, 1.0, float(cfg.get('point_alpha', 0.92)), 0.05)
        cfg['show_mean'] = st.checkbox('평균(Mean) 마커 표시', value=bool(cfg.get('show_mean', True)))
        if cfg['show_mean']:
            mm_opts = ['D', 's', 'o', '^', 'X']
            cur_mm = cfg.get('mean_marker', 'D')
            cfg['mean_marker'] = st.selectbox('평균 마커 모양', mm_opts, index=mm_opts.index(cur_mm) if cur_mm in mm_opts else 0)
            cfg['mean_size'] = st.slider('평균 마커 크기', 15, 80, int(cfg.get('mean_size', 30)), 2)
        st.divider()
        cfg['show_bg_shading'] = st.checkbox('패밀리 배경 음영 표시', value=bool(cfg.get('show_bg_shading', True)))
        if cfg['show_bg_shading']:
            cfg['bg_alpha'] = st.slider('배경 음영 진하기', 0.1, 1.0, float(cfg.get('bg_alpha', 0.60)), 0.05)
        cfg['show_dividers'] = st.checkbox('그룹 구분 수직선 표시', value=bool(cfg.get('show_dividers', True)))
        cfg['jv_lw'] = st.slider('J-V 곡선 굵기 (Tab 2)', 1.0, 4.0, float(cfg.get('jv_lw', 2.1)), 0.1)

    # --- 6. Export Settings ---
    with st.expander('6. 내보내기 해상도 (DPI)', expanded=False):
        export_dpi = st.select_slider('PNG 해상도 (DPI)', options=[150, 300, 600], value=300)

# Stop gracefully with welcome guide if no data loaded yet (e.g. cloud fresh load)
if df_loaded.empty:
    st.markdown('## 📊 JV Figure Studio — 24/7 Publication J-V & Boxplot Editor')
    st.markdown(
        """
        왼쪽 사이드바에서 **J-V 측정 파일(`.csv`, `.xlsx`, `.xls`) 여러 개** 또는 **폴더를 압축한 `.zip` 파일**을 드래그해 올려주세요!

        ### 주요 기능
        1. **자동 이름 분석 & 사용자 키워드 분류**: `[그룹명]_셀...` 패턴을 자동 인식하거나, **`"이 키워드가 들어간 파일 → 내가 원하는 카테고리명"`** 규칙을 직접 지정할 수 있습니다.
        2. **6종 논문/저널 내장 프리셋**: Nature, ACS/Adv. Mater./Joule(Boxed), OriginPro Classic, Cell Minimal, PPT Bold, Grayscale 중 원클릭 선택 후 폰트·굵기·테두리·색상을 실시간 수정.
        3. **고해상도 벡터 내보내기**: 300/600 dpi **PNG**, PPT/Illustrator/Inkscape에서 글자까지 직접 편집 가능한 **SVG**, 논문 투고용 **PDF**, 요약 **Excel/CSV** 원클릭 저장.
        4. **보안**: 업로드한 측정 파일은 세션 메모리에서만 임시 처리되며 서버 디스크에 저장되지 않습니다.
        """
    )
    st.stop()

# ==============================================================================
# CATEGORY CLASSIFICATION PANEL (Auto-Detect vs Custom Keyword Rules)
# ==============================================================================
st.success(f'✅ 총 **{len(df_loaded)}개 픽셀** (자동 인식 {len(auto_groups)}개 그룹) 로드 완료')

with st.expander('🏷️ 파일 분류 방식 (자동 분석 vs 키워드 → 카테고리 직접 지정) & 스캔 필터', expanded=False):
    cm1, cm2, cm3 = st.columns([1.4, 1.0, 1.0])
    with cm1:
        class_mode = st.radio(
            '카테고리 분류 방식',
            ['🤖 파일명 자동 분석 (Auto)', '✍️ 키워드 → 카테고리 직접 지정'],
            index=0,
            horizontal=True,
        )
    with cm2:
        scan_choice = st.selectbox('스캔 방향', ['Reverse', 'Forward'], index=0)
    with cm3:
        clamp_shorted = st.checkbox('쇼트(Jsc≤0)→0 보정', value=True)
        omit_ff100 = st.checkbox('드롭아웃(FF>100%) 제외', value=True)
        drop_dead = st.checkbox('데드셀(PCE≤0.01%) 제외', value=False)

    if class_mode.startswith('✍️'):
        st.caption(
            '💡 파일명(또는 ZIP 내부 경로)에 **포함 키워드**가 들어 있으면 지정한 **카테고리명**으로 자동 묶입니다. '
            '위에서 아래 순서대로 첫 번째 일치 규칙이 적용되며, **쉼표(`,`)로 구분하면 모두 포함(AND)** 조건이 됩니다. '
            '*(예: `Biedot, 12mg, 1.5k` → `BiEDOT 12mg (1.5k)`)*'
        )
        btn_c1, btn_c2 = st.columns([1.2, 1.8])
        with btn_c1:
            if st.button('⚡ 현재 자동 인식 그룹으로 규칙 초안 채우기', use_container_width=True):
                st.session_state['keyword_rules'] = [
                    {'keyword': g, 'category': g, 'family': df_loaded.loc[df_loaded['auto_group'] == g, 'family'].iloc[0]}
                    for g in auto_groups
                ]
                st.rerun()
        with btn_c2:
            only_matched = st.checkbox(
                '규칙에 매칭된 파일만 그래프에 포함 (매칭 안 된 파일 자동 제외)',
                value=False,
                help='100개 넘는 파일 중 내가 지정한 키워드 그룹만 골라 비교할 때 매우 유용합니다!',
            )

        rules_in_df = pd.DataFrame(st.session_state['keyword_rules'] or [{'keyword': '', 'category': '', 'family': ''}])
        for req_col in ('keyword', 'category', 'family'):
            if req_col not in rules_in_df.columns:
                rules_in_df[req_col] = ''

        edited_rules_df = st.data_editor(
            rules_in_df[['keyword', 'category', 'family']],
            column_config={
                'keyword': st.column_config.TextColumn('포함 키워드 (쉼표=AND)', width='large', help='대소문자 무시. 예: spiro 또는 Biedot, 12mg, 1.5k'),
                'category': st.column_config.TextColumn('지정 카테고리명 (X축 그룹)', width='medium'),
                'family': st.column_config.TextColumn('색상 패밀리 (비우면 자동)', width='medium'),
            },
            num_rows='dynamic',
            use_container_width=True,
            hide_index=True,
            key='keyword_rules_editor',
        )
        active_rules = edited_rules_df.fillna('').to_dict(orient='records')
        st.session_state['keyword_rules'] = active_rules

        df_classified, records_classified, ordered_groups_all = apply_keyword_rules(
            df_loaded,
            records_loaded,
            rules=active_rules,
            keep_unmatched=not only_matched,
        )

        # Live classification preview
        if not df_classified.empty:
            prev_df = (
                df_classified.groupby(['group', 'family'], sort=False)
                .agg(파일수=('file', 'count'), 예시파일=('file', 'first'))
                .reset_index()
                .rename(columns={'group': '인식된 카테고리', 'family': '색상 패밀리'})
            )
            st.markdown('**🔎 매칭 결과 미리보기**')
            st.dataframe(prev_df, hide_index=True, use_container_width=True)
    else:
        df_classified = df_loaded.copy()
        records_classified = records_loaded
        ordered_groups_all = list(auto_groups)

    if df_classified.empty or not ordered_groups_all:
        st.warning('조건에 매칭된 파일이 없습니다. 키워드 철자를 확인하거나 "매칭 안 된 파일 자동 제외"를 해제해 주세요.')
        st.stop()

    # Group selection & ordering bar
    st.divider()
    # Smart quick filter buttons when standard lab groups exist
    has_spiro_dadad = any(g.lower().startswith('ref spiro') for g in ordered_groups_all) and len(ordered_groups_all) > 6
    has_ptaa_sam = any(g.lower().startswith('ref ptaa') for g in ordered_groups_all) and any('sam' in g.lower() for g in ordered_groups_all)

    default_selected = list(ordered_groups_all)
    if class_mode.startswith('🤖') and (has_spiro_dadad or has_ptaa_sam):
        q_opts = ['전체 그룹']
        if has_spiro_dadad:
            q_opts.insert(0, 'DADAD + Ref Spiro (Ref 최좌측)')
        if has_ptaa_sam:
            q_opts.insert(1 if has_spiro_dadad else 0, 'Ref PTAA + SAM')
        quick_pick = st.radio('빠른 그룹 세트', q_opts, horizontal=True)
        if quick_pick.startswith('DADAD'):
            non_excl = [g for g in ordered_groups_all if not g.lower().startswith(('ref ptaa', 'sam '))]
            default_selected = (['Ref spiro'] if 'Ref spiro' in non_excl else []) + [g for g in non_excl if g != 'Ref spiro']
        elif quick_pick.startswith('Ref PTAA'):
            default_selected = [g for g in ordered_groups_all if g.lower().startswith(('ref ptaa', 'sam '))]

    selected_groups = st.multiselect(
        '그래프에 포함할 카테고리 & X축 순서 (순서대로 왼쪽→오른쪽 배치)',
        options=ordered_groups_all,
        default=default_selected,
    )

if not selected_groups:
    st.warning('최소 1개 이상의 카테고리를 선택해 주세요.')
    st.stop()

# Build family map & color picker in sidebar (now that families are finalized!)
family_map: Dict[str, str] = {}
unique_families: List[str] = []
for g in selected_groups:
    fam = df_classified.loc[df_classified['group'] == g, 'family'].iloc[0]
    family_map[g] = fam
    if fam not in unique_families:
        unique_families.append(fam)

with st.sidebar:
    with st.expander('7. 색상 팔레트 & 패밀리 컬러피커', expanded=False):
        pal_names = list(PALETTES.keys())
        cur_pal = cfg.get('palette_name', pal_names[0])
        chosen_pal = st.selectbox('기본 컬러 팔레트', pal_names, index=pal_names.index(cur_pal) if cur_pal in pal_names else 0)
        if chosen_pal != cur_pal:
            cfg['palette_name'] = chosen_pal
            st.session_state['custom_family_colors'] = {}

        base_colors = PALETTES[chosen_pal]
        family_colors: Dict[str, str] = {}
        cols_c = st.columns(2)
        for fi, fam in enumerate(unique_families):
            default_hex = st.session_state['custom_family_colors'].get(fam, base_colors[fi % len(base_colors)])
            with cols_c[fi % 2]:
                picked = st.color_picker(f'{fam}', value=default_hex, key=f'cp_{chosen_pal}_{fam}')
            family_colors[fam] = picked
            st.session_state['custom_family_colors'][fam] = picked

        cfg['fig_bg'] = st.color_picker('캔버스 배경색', value=cfg.get('fig_bg', '#FFFFFF'))

# Apply clean scan filters
scan_key = 'rev' if scan_choice == 'Reverse' else 'fwd'
df_clean = apply_clean_filters(
    df_classified,
    scan=scan_key,
    clamp_shorted=clamp_shorted,
    omit_ff_over_100=omit_ff100,
    drop_dead_pixels=drop_dead,
)

# Concise default X-axis labels
default_group_labels: Dict[str, str] = {}
for g in selected_groups:
    n_pix = int((df_clean['group'] == g).sum())
    if g.lower().startswith('ref'):
        default_group_labels[g] = f'{g}\n(n={n_pix})'
    elif len(selected_groups) > 6 and len(g.split()) >= 3:
        parts = g.split()
        default_group_labels[g] = f'{parts[1]}\n{parts[2]}'
    else:
        default_group_labels[g] = g

# ==============================================================================
# MAIN TABS
# ==============================================================================
tab1, tab2, tab3 = st.tabs([
    '📦 4-Panel Box Plot (PCE · Jsc · Voc · FF)',
    '📈 J-V Curves & Shunt Diagnostics',
    '📋 Summary Table & Export',
])

# --- TAB 1: BOX PLOT ---
with tab1:
    c_top1, c_top2, c_top3, c_top4 = st.columns([1.2, 1.0, 1.0, 1.2])
    with c_top1:
        default_layout = '2x2' if len(selected_groups) <= 6 else '4x1'
        layout_choice = st.radio('배치 레이아웃', ['4x1', '2x2'], index=0 if default_layout == '4x1' else 1, horizontal=True)
    with c_top2:
        def_w = 15.0 if layout_choice == '4x1' else 12.2
        fig_w = st.number_input('가로 크기 (inch)', 6.0, 24.0, def_w, 0.5)
    with c_top3:
        def_h = 13.0 if layout_choice == '4x1' else 9.2
        fig_h = st.number_input('세로 크기 (inch)', 5.0, 22.0, def_h, 0.5)
    with c_top4:
        callout_opt = st.selectbox(
            '수치 배지 (max / avg)',
            ['패밀리별 최고만', '모든 그룹 표시', '숨김'],
            index=1 if len(selected_groups) <= 6 else 0,
        )
        callout_mode = {'패밀리별 최고만': 'best_per_family', '모든 그룹 표시': 'all', '숨김': 'none'}[callout_opt]

    with st.expander('✏️ 제목 · 축 라벨 · Y축 범위 · X항목 표시명 직접 수정', expanded=False):
        ct1, ct2 = st.columns(2)
        with ct1:
            bp_title = st.text_input('그래프 전체 제목', value=f'Device Performance Distribution ({scan_choice} Scan)')
            bp_xlabel = st.text_input('X축 제목 (4x1 하단)', value='Condition')
        with ct2:
            bp_footnote = st.text_input('하단 주석 (비워두면 숨김)', value=f'{scan_choice} scan | Style: {st.session_state["active_preset"]}')
            show_ohmic_25 = st.checkbox('FF 패널에 Ohmic 한계선 (25%) 표시', value=False)

        st.markdown('**Y축 이름 & 수동 범위 (비워두면 자동 스케일)**')
        y_labels: Dict[str, str] = {}
        y_limits: Dict[str, Any] = {}
        yc = st.columns(4)
        for yi, (mk, dlbl) in enumerate([('PCE', 'PCE (%)'), ('Jsc', 'Jsc (mA/cm²)'), ('Voc', 'Voc (V)'), ('FF', 'FF (%)')]):
            with yc[yi]:
                y_labels[mk] = st.text_input(f'{mk} Y라벨', value=dlbl, key=f'ylbl_{mk}')
                ymin_s = st.text_input(f'{mk} min', value='', key=f'ymin_{mk}', placeholder='auto')
                ymax_s = st.text_input(f'{mk} max', value='', key=f'ymax_{mk}', placeholder='auto')
                try:
                    v0 = float(ymin_s) if ymin_s.strip() != '' else None
                except ValueError:
                    v0 = None
                try:
                    v1 = float(ymax_s) if ymax_s.strip() != '' else None
                except ValueError:
                    v1 = None
                y_limits[mk] = (v0, v1)

        st.markdown('**X축 카테고리 표시 라벨 수정** (`\\n`으로 줄바꿈 가능)')
        lbl_df_in = pd.DataFrame({
            '카테고리': selected_groups,
            'X축 표시명': [default_group_labels[g].replace('\n', '\\n') for g in selected_groups],
        })
        edited_lbl_df = st.data_editor(
            lbl_df_in,
            disabled=['카테고리'],
            hide_index=True,
            use_container_width=True,
            key='xlabel_editor',
        )
        group_labels = {
            row['카테고리']: str(row['X축 표시명']).replace('\\n', '\n')
            for _, row in edited_lbl_df.iterrows()
        }

    fig_bp = render_boxplot_figure(
        df=df_clean,
        ordered_groups=selected_groups,
        group_labels=group_labels,
        family_map=family_map,
        family_colors=family_colors,
        cfg=cfg,
        layout=layout_choice,
        fig_size=(float(fig_w), float(fig_h)),
        title=bp_title,
        xlabel=bp_xlabel,
        y_labels=y_labels,
        y_limits=y_limits,
        show_ohmic_25=show_ohmic_25,
        callout_mode=callout_mode,
        footnote=bp_footnote,
    )
    st.pyplot(fig_bp, use_container_width=True)

    d1, d2, d3 = st.columns(3)
    with d1:
        st.download_button(
            f'⬇️ PNG ({export_dpi} dpi)',
            data=fig_to_bytes(fig_bp, 'png', dpi=export_dpi),
            file_name=f'boxplot_{scan_key}_{export_dpi}dpi.png',
            mime='image/png',
            use_container_width=True,
        )
    with d2:
        st.download_button(
            '⬇️ SVG 벡터 (PPT/Illustrator/Inkscape 편집)',
            data=fig_to_bytes(fig_bp, 'svg', dpi=export_dpi),
            file_name=f'boxplot_{scan_key}.svg',
            mime='image/svg+xml',
            use_container_width=True,
        )
    with d3:
        st.download_button(
            '⬇️ PDF 벡터 (논문 투고용)',
            data=fig_to_bytes(fig_bp, 'pdf', dpi=export_dpi),
            file_name=f'boxplot_{scan_key}.pdf',
            mime='application/pdf',
            use_container_width=True,
        )
    plt.close(fig_bp)

# --- TAB 2: J-V CURVES & DIAGNOSTICS ---
with tab2:
    jv_mode = st.radio(
        '그래프 종류',
        ['Champion J-V 비교', '선택 그룹 전체 픽셀 J-V 그리드', 'Rsh vs Voc 션트 진단'],
        horizontal=True,
    )

    if jv_mode == 'Champion J-V 비교':
        jc1, jc2, jc3, jc4 = st.columns([2.2, 1.0, 1.0, 1.0])
        with jc1:
            default_champs = []
            for fam in unique_families:
                f_grps = [g for g in selected_groups if family_map[g] == fam]
                best_g = max(
                    f_grps,
                    key=lambda g: df_clean.loc[df_clean['group'] == g, 'PCE'].mean()
                    if not df_clean.loc[df_clean['group'] == g, 'PCE'].empty else -1,
                )
                default_champs.append(best_g)
            jv_groups = st.multiselect('비교할 그룹 선택', options=selected_groups, default=default_champs)
        with jc2:
            show_fwd = st.checkbox('Forward 점선 표시', value=True)
            jv_leg_loc = st.selectbox('범례 위치', ['upper right', 'lower left', 'upper left', 'best'], index=0)
        with jc3:
            jv_xmin = st.number_input('V min (V)', -0.5, 0.5, -0.1, 0.05)
            jv_xmax = st.number_input('V max (V)', 0.5, 1.6, 1.18, 0.05)
        with jc4:
            jv_ymin = st.number_input('J min (mA/cm²)', -15.0, 0.0, -3.0, 1.0)
            jv_ymax = st.number_input('J max (mA/cm²)', 5.0, 35.0, 26.5, 1.0)

        jv_title = st.text_input('J-V 그래프 제목', value='Champion J-V Curves')
        if jv_groups:
            fig_jv = render_champion_jv_figure(
                records=records_classified,
                selected_groups=jv_groups,
                group_labels=group_labels,
                family_map=family_map,
                family_colors=family_colors,
                cfg=cfg,
                fig_size=(8.8, 5.8),
                title=jv_title,
                show_forward=show_fwd,
                xlim=(jv_xmin, jv_xmax),
                ylim=(jv_ymin, jv_ymax),
                legend_loc=jv_leg_loc,
            )
            st.pyplot(fig_jv, use_container_width=True)
            e1, e2, e3 = st.columns(3)
            with e1:
                st.download_button(f'⬇️ PNG ({export_dpi} dpi)', fig_to_bytes(fig_jv, 'png', export_dpi), 'champion_jv.png', 'image/png', use_container_width=True)
            with e2:
                st.download_button('⬇️ SVG (편집용)', fig_to_bytes(fig_jv, 'svg', export_dpi), 'champion_jv.svg', 'image/svg+xml', use_container_width=True)
            with e3:
                st.download_button('⬇️ PDF (투고용)', fig_to_bytes(fig_jv, 'pdf', export_dpi), 'champion_jv.pdf', 'application/pdf', use_container_width=True)
            plt.close(fig_jv)

    elif jv_mode == '선택 그룹 전체 픽셀 J-V 그리드':
        gc1, gc2, gc3 = st.columns(3)
        with gc1:
            g_ncols = st.slider('가로 열 개수', 1, 5, min(4, len(selected_groups)))
        with gc2:
            g_fwd = st.checkbox('Forward 점선 표시', value=True, key='grid_fwd')
        with gc3:
            g_ymax = st.number_input('J max (mA/cm²)', 5.0, 35.0, 26.5, 1.0, key='grid_ymax')

        fig_grid = render_all_jv_grid_figure(
            records=records_classified,
            ordered_groups=selected_groups,
            family_map=family_map,
            family_colors=family_colors,
            cfg=cfg,
            ncols=g_ncols,
            show_forward=g_fwd,
            ylim=(-4.0, g_ymax),
        )
        st.pyplot(fig_grid, use_container_width=True)
        e1, e2, e3 = st.columns(3)
        with e1:
            st.download_button(f'⬇️ PNG ({export_dpi} dpi)', fig_to_bytes(fig_grid, 'png', export_dpi), 'all_jv_grid.png', 'image/png', use_container_width=True)
        with e2:
            st.download_button('⬇️ SVG', fig_to_bytes(fig_grid, 'svg', export_dpi), 'all_jv_grid.svg', 'image/svg+xml', use_container_width=True)
        with e3:
            st.download_button('⬇️ PDF', fig_to_bytes(fig_grid, 'pdf', export_dpi), 'all_jv_grid.pdf', 'application/pdf', use_container_width=True)
        plt.close(fig_grid)

    else:
        rc1, rc2 = st.columns(2)
        with rc1:
            shunt_cut = st.number_input('션트 기준선 Rsh (Ω·cm²)', 0.0, 500.0, 30.0, 5.0)
        with rc2:
            rsh_title = st.text_input('진단 그래프 제목', value='Shunt Resistance (Rsh) vs. Voc')

        fig_rsh = render_rsh_voc_figure(
            df=df_clean,
            ordered_groups=selected_groups,
            family_map=family_map,
            family_colors=family_colors,
            cfg=cfg,
            shunt_threshold=shunt_cut,
            title=rsh_title,
        )
        st.pyplot(fig_rsh, use_container_width=True)
        e1, e2, e3 = st.columns(3)
        with e1:
            st.download_button(f'⬇️ PNG ({export_dpi} dpi)', fig_to_bytes(fig_rsh, 'png', export_dpi), 'rsh_voc_diag.png', 'image/png', use_container_width=True)
        with e2:
            st.download_button('⬇️ SVG', fig_to_bytes(fig_rsh, 'svg', export_dpi), 'rsh_voc_diag.svg', 'image/svg+xml', use_container_width=True)
        with e3:
            st.download_button('⬇️ PDF', fig_to_bytes(fig_rsh, 'pdf', export_dpi), 'rsh_voc_diag.pdf', 'application/pdf', use_container_width=True)
        plt.close(fig_rsh)

# --- TAB 3: SUMMARY TABLE & EXCEL EXPORT ---
with tab3:
    st.subheader(f'카테고리별 요약 통계 ({scan_choice} Scan)')
    sum_rows = []
    for idx, g in enumerate(selected_groups, 1):
        sub = df_clean[df_clean['group'] == g]
        sum_rows.append({
            '#': idx,
            'Category': g,
            'Family': family_map[g],
            'n': len(sub),
            'PCE Mean (%)': round(sub['PCE'].mean(), 2),
            'PCE SD (%)': round(sub['PCE'].std(), 2),
            'PCE Max (%)': round(sub['PCE'].max(), 2),
            'Jsc Mean (mA/cm²)': round(sub['Jsc'].mean(), 2),
            'Voc Mean (V)': round(sub['Voc'].mean(), 3),
            'Voc Max (V)': round(sub['Voc'].max(), 3),
            'FF Mean (%)': round(sub['FF'].mean(), 1),
            'Rsh Med (Ω·cm²)': round(sub['Rsh'].median(), 1),
            'Rs Med (Ω·cm²)': round(sub['Rs'].median(), 1),
            'HI Med (%)': round(sub['HI_pct'].median(), 1),
        })
    sdf = pd.DataFrame(sum_rows)
    st.dataframe(sdf, hide_index=True, use_container_width=True)

    pix_cols = ['group', 'family', 'cell', 'file', 'time_str', 'PCE', 'Jsc', 'Voc', 'FF', 'Rs', 'Rsh', 'HI_pct', 'glitch']
    pix_df = df_clean[df_clean['group'].isin(selected_groups)][pix_cols].copy()

    # Build Excel workbook bytes (Summary + All Pixels in 2 sheets)
    xl_buf = io.BytesIO()
    try:
        with pd.ExcelWriter(xl_buf, engine='openpyxl') as writer:
            sdf.to_excel(writer, sheet_name='Summary', index=False)
            pix_df.to_excel(writer, sheet_name='All_Pixels', index=False)
        xl_bytes = xl_buf.getvalue()
    except Exception:
        xl_bytes = None

    ec1, ec2 = st.columns(2)
    with ec1:
        st.download_button(
            '⬇️ 요약 CSV 다운로드',
            data=sdf.to_csv(index=False).encode('utf-8-sig'),
            file_name=f'jv_summary_{scan_key}.csv',
            mime='text/csv',
            use_container_width=True,
        )
    with ec2:
        if xl_bytes is not None:
            st.download_button(
                '⬇️ 통합 Excel (.xlsx) 다운로드 (Summary + All Pixels)',
                data=xl_bytes,
                file_name=f'jv_analysis_{scan_key}.xlsx',
                mime='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',
                use_container_width=True,
            )

    st.subheader('개별 픽셀 상세 & 이상치 플래그')
    st.dataframe(pix_df, hide_index=True, use_container_width=True)
