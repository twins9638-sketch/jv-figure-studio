"""JV Figure Studio — 24/7 Cloud & Local Publication-Grade J-V / Boxplot / Chronological 4-in-1 Studio."""
import io
import os
import json
import copy
from typing import Dict, List, Any, Optional, Tuple
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

from jv_parser import (
    load_folder_dataset,
    load_uploaded_files,
    apply_keyword_rules,
    apply_po_groups,
    parse_po_selection,
    apply_clean_filters,
)
from presets import PRESETS, PALETTES, COMMON_DEFAULTS
from plotting import (
    FONT_FALLBACK_MAP,
    LEGEND_LOCATIONS,
    render_boxplot_figure,
    render_champion_jv_figure,
    render_all_jv_grid_figure,
    render_rsh_voc_figure,
    render_chronological_4in1_plotly,
    render_chronological_4in1_mpl,
    render_po_jv_overlay,
    fig_to_bytes,
)
from exporters import (
    generate_origin_wide_excel,
    generate_veusz_vsz_boxplot,
    generate_veusz_vsz_jv,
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


def parse_opt_float(s: str) -> Optional[float]:
    s = str(s).strip()
    if not s:
        return None
    try:
        return float(s)
    except ValueError:
        return None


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
    else:
        for k, v in COMMON_DEFAULTS.items():
            st.session_state['style_cfg'].setdefault(k, v)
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
# SIDEBAR: DATA + PRESETS + GLOBAL STYLE CONTROLS
# ==============================================================================
with st.sidebar:
    st.title('📊 JV Figure Studio')
    st.caption('Cloud · Mobile · Desktop Publication Style Editor')

    # --- 1. Data Input ---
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

    # --- 3. Typography & Text Element Toggles ---
    with st.expander('3. 폰트 · 글자체 · 텍스트 유무 (전체 공통)', expanded=False):
        font_options = list(FONT_FALLBACK_MAP.keys())
        cur_font = cfg.get('font_family', 'Arial')
        cfg['font_family'] = st.selectbox('글꼴 (Font Family)', font_options, index=font_options.index(cur_font) if cur_font in font_options else 0)

        fcol1, fcol2 = st.columns(2)
        with fcol1:
            cfg['font_style'] = st.selectbox('기울임 (Style)', ['normal', 'italic'], index=0 if cfg.get('font_style', 'normal') == 'normal' else 1)
            cfg['title_bold'] = st.checkbox('제목 Bold', value=bool(cfg.get('title_bold', True)))
            cfg['bold_labels'] = st.checkbox('축 라벨 Bold', value=bool(cfg.get('bold_labels', True)))
            cfg['tick_bold'] = st.checkbox('눈금 숫자 Bold', value=bool(cfg.get('tick_bold', False)))
        with fcol2:
            cfg['show_title'] = st.checkbox('전체 제목 표시', value=bool(cfg.get('show_title', True)))
            cfg['show_axis_labels'] = st.checkbox('X/Y 축 라벨 표시', value=bool(cfg.get('show_axis_labels', True)))
            cfg['show_panel_letters'] = st.checkbox('패널 번호(A~D) 표시', value=bool(cfg.get('show_panel_letters', True)))
            cfg['show_family_headers'] = st.checkbox('상단 그룹 헤더 표시', value=bool(cfg.get('show_family_headers', True)))
            cfg['show_footnote'] = st.checkbox('하단 주석 표시', value=bool(cfg.get('show_footnote', True)))

        st.divider()
        cfg['title_size'] = st.slider('전체 제목 크기', 9.0, 22.0, float(cfg.get('title_size', 14.0)), 0.5)
        cfg['axis_label_size'] = st.slider('축 라벨 (Y/X) 크기', 7.5, 18.0, float(cfg.get('axis_label_size', 11.5)), 0.5)
        cfg['tick_label_size'] = st.slider('눈금 / X항목 글자 크기', 6.5, 16.0, float(cfg.get('tick_label_size', 9.8)), 0.5)
        cfg['header_size'] = st.slider('상단 그룹 헤더 크기', 6.5, 15.0, float(cfg.get('header_size', 9.0)), 0.5)
        cfg['annot_size'] = st.slider('max/avg 배지 & 주석 크기', 6.0, 13.0, float(cfg.get('annot_size', 8.0)), 0.5)
        cfg['xtick_rotation'] = st.slider('X축 라벨 회전 각도 (°)', 0, 60, int(cfg.get('xtick_rotation', 0)), 5)

    # --- 4. Global Legend Controls ---
    with st.expander('4. 범례 (Legend) 기본 설정 (전체 공통)', expanded=False):
        cfg['show_legend'] = st.checkbox('범례 표시 (ON/OFF)', value=bool(cfg.get('show_legend', True)))
        cur_loc = cfg.get('legend_loc', 'upper right')
        cfg['legend_loc'] = st.selectbox(
            '범례 기본 위치',
            LEGEND_LOCATIONS,
            index=LEGEND_LOCATIONS.index(cur_loc) if cur_loc in LEGEND_LOCATIONS else 0,
            help='outside top / outside right 선택 시 그래프 바깥에 배치되어 곡선을 가리지 않습니다.',
        )
        lcol1, lcol2 = st.columns(2)
        with lcol1:
            cfg['legend_frame'] = st.checkbox('범례 테두리 박스', value=bool(cfg.get('legend_frame', True)))
            cfg['legend_bold'] = st.checkbox('범례 글자 Bold', value=bool(cfg.get('legend_bold', False)))
        with lcol2:
            cfg['legend_ncol'] = st.number_input('열 개수 (0=자동)', 0, 6, int(cfg.get('legend_ncol', 0)), 1)
        cfg['legend_size'] = st.slider('범례 글자 크기', 6.0, 15.0, float(cfg.get('legend_size', 8.5)), 0.5)

    # --- 5. Frame, Borders & Grid ---
    with st.expander('5. 테두리(Box/Open) · 눈금 · 그리드', expanded=False):
        cfg['boxed_spines'] = st.checkbox('4면 테두리 닫기 (Origin / ACS 박스형)', value=bool(cfg.get('boxed_spines', False)))
        cfg['spine_width'] = st.slider('테두리 선 굵기 (pt)', 0.5, 2.5, float(cfg.get('spine_width', 1.0)), 0.1)
        tdir_opts = ['out', 'in', 'inout']
        cur_td = cfg.get('tick_direction', 'out')
        cfg['tick_direction'] = st.selectbox('눈금 방향', tdir_opts, index=tdir_opts.index(cur_td) if cur_td in tdir_opts else 0)
        cfg['tick_length'] = st.slider('눈금 길이', 2.0, 8.0, float(cfg.get('tick_length', 4.5)), 0.5)
        cfg['minor_ticks'] = st.checkbox('보조 눈금 (Minor ticks) 표시', value=bool(cfg.get('minor_ticks', False)))
        cfg['show_grid'] = st.checkbox('그리드 표시', value=bool(cfg.get('show_grid', True)))
        if cfg['show_grid']:
            cfg['grid_alpha'] = st.slider('그리드 투명도', 0.1, 1.0, float(cfg.get('grid_alpha', 0.5)), 0.05)
            gs_opts = ['--', '-', ':', '-.']
            cur_gs = cfg.get('grid_style', '--')
            cfg['grid_style'] = st.selectbox('그리드 선 스타일', gs_opts, index=gs_opts.index(cur_gs) if cur_gs in gs_opts else 0)

    # --- 6. Boxplot, Markers & Lines ---
    with st.expander('6. 박스 · 데이터 점 · 평균 · 선 굵기', expanded=False):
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
        cfg['jv_lw'] = st.slider('J-V 곡선 굵기', 1.0, 4.0, float(cfg.get('jv_lw', 2.1)), 0.1)

    # --- 7. Export Settings ---
    with st.expander('7. 내보내기 해상도 (DPI)', expanded=False):
        export_dpi = st.select_slider('PNG 해상도 (DPI)', options=[150, 300, 600], value=300)

if df_loaded.empty:
    st.markdown('## 📊 JV Figure Studio — 24/7 Publication J-V, Boxplot & Chronological 4-in-1 Studio')
    st.markdown(
        """
        왼쪽 사이드바에서 **J-V 측정 파일(`.csv`, `.xlsx`, `.xls`) 여러 개** 또는 **폴더를 압축한 `.zip` 파일**을 드래그해 올려주세요!

        ### 지원 기능
        1. **🕒 측정순서 전체 4-in-1 대시보드 (Processing Order 1 → N)**: 가장 먼저 측정한 파일(좌)부터 나중 측정(우)까지 PCE·Jsc·Voc·FF를 Reverse/Forward 동시 표시 (Plotly 호버 HTML + 논문용 Matplotlib).
        2. **📦 4패널 박스플롯 + 📈 J-V 오버레이(그룹/PO 번호 기반) + Rsh–Voc 션트 진단**: 파일명 자동 분류, 키워드 매핑, Processing Order 범위 그룹핑(`1-5, 6-10`, `(5,5,5)`) 모두 지원.
        3. **6종 논문 프리셋 & 완전 커스터마이즈**: 모든 그래프의 글꼴·글자체·범례 위치/유무·축 범위 실시간 편집.
        4. **원클릭 내보내기**: 300/600 dpi **PNG**, 편집 가능 **SVG**, 투고용 **PDF**, 인터랙티브 **HTML**, **OriginPro/Veusz용 Wide Excel (`.xlsx`)**, 네이티브 **Veusz 프로젝트(`.vsz`)**.
        """
    )
    st.stop()

# ==============================================================================
# CATEGORY CLASSIFICATION PANEL (Auto / Keyword Rules / PO Ranges)
# ==============================================================================
st.success(f'✅ 총 **{len(df_loaded)}개 픽셀** (Processing Order `1 ~ {int(df_loaded["Processing_Order"].max())}`, 자동 인식 {len(auto_groups)}개 그룹) 로드 완료')

with st.expander('🏷️ 파일 분류 방식 (자동 분석 / 키워드 지정 / PO 번호 그룹핑) & 스캔 필터', expanded=False):
    cm1, cm2, cm3 = st.columns([1.8, 0.9, 1.1])
    with cm1:
        class_mode = st.radio(
            '카테고리 분류 방식',
            ['🤖 파일명 자동 분석', '✍️ 키워드 → 카테고리 지정', '🔢 PO 번호 범위 그룹핑 (1-5, 6-10)'],
            index=0,
            horizontal=True,
        )
    with cm2:
        scan_choice = st.selectbox('박스플롯 스캔 방향', ['Reverse', 'Forward'], index=0)
    with cm3:
        clamp_shorted = st.checkbox('쇼트(Jsc≤0)→0 보정', value=True)
        omit_ff100 = st.checkbox('드롭아웃(FF>100%) 제외', value=True)
        drop_dead = st.checkbox('데드셀(PCE≤0.01%) 제외', value=False)

    if class_mode.startswith('✍️'):
        st.caption(
            '💡 **포함 키워드**가 파일명/경로에 들어 있으면 지정한 **카테고리명**으로 묶입니다. '
            '위→아래 첫 일치 적용, **쉼표(`,`) = AND 조건** *(예: `Biedot, 12mg, 1.5k` → `BiEDOT Opt`)*.'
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
            only_matched = st.checkbox('규칙에 매칭된 파일만 포함 (나머지 자동 제외)', value=False)

        rules_in_df = pd.DataFrame(st.session_state['keyword_rules'] or [{'keyword': '', 'category': '', 'family': ''}])
        for req_col in ('keyword', 'category', 'family'):
            if req_col not in rules_in_df.columns:
                rules_in_df[req_col] = ''

        edited_rules_df = st.data_editor(
            rules_in_df[['keyword', 'category', 'family']],
            column_config={
                'keyword': st.column_config.TextColumn('포함 키워드 (쉼표=AND)', width='large'),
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
            df_loaded, records_loaded, rules=active_rules, keep_unmatched=not only_matched,
        )
        if not df_classified.empty:
            prev_df = (
                df_classified.groupby(['group', 'family'], sort=False)
                .agg(파일수=('file', 'count'), PO범위=('Processing_Order', lambda s: f'{int(s.min())}~{int(s.max())}'), 예시파일=('file', 'first'))
                .reset_index()
                .rename(columns={'group': '인식된 카테고리', 'family': '색상 패밀리'})
            )
            st.dataframe(prev_df, hide_index=True, use_container_width=True)

    elif class_mode.startswith('🔢'):
        st.caption(
            '💡 기존 3번 스크립트와 동일한 문법입니다: 범위 `1-5, 6-10`, 개수 `1(5), 6(5)`, 순차 `(5,5,5)`, 또는 이름 지정 `Ref:1-5, Opt:6-10`'
        )
        max_po = int(df_loaded['Processing_Order'].max())
        default_po_expr = f'1-{min(5, max_po)}, {min(6, max_po)}-{min(10, max_po)}' if max_po > 5 else f'1-{max_po}'
        po_expr = st.text_input('Processing Order 그룹 식 입력', value=default_po_expr)
        df_classified, records_classified, ordered_groups_all = apply_po_groups(df_loaded, records_loaded, po_expr)
    else:
        df_classified = df_loaded.copy()
        records_classified = records_loaded
        ordered_groups_all = list(auto_groups)

    if df_classified.empty or not ordered_groups_all:
        st.warning('매칭된 데이터가 없습니다. 규칙이나 PO 범위를 확인해 주세요.')
        st.stop()

    st.divider()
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
        '박스플롯 / J-V에 포함할 카테고리 & X축 순서 (왼쪽→오른쪽)',
        options=ordered_groups_all,
        default=default_selected,
    )

if not selected_groups:
    st.warning('최소 1개 이상의 카테고리를 선택해 주세요.')
    st.stop()

# Family map & color pickers
family_map: Dict[str, str] = {}
unique_families: List[str] = []
for g in selected_groups:
    fam = df_classified.loc[df_classified['group'] == g, 'family'].iloc[0]
    family_map[g] = fam
    if fam not in unique_families:
        unique_families.append(fam)

with st.sidebar:
    with st.expander('8. 색상 팔레트 & 패밀리 컬러피커', expanded=False):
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

scan_key = 'rev' if scan_choice == 'Reverse' else 'fwd'
df_clean = apply_clean_filters(
    df_classified,
    scan=scan_key,
    clamp_shorted=clamp_shorted,
    omit_ff_over_100=omit_ff100,
    drop_dead_pixels=drop_dead,
)

# Also prepare clean Rev & Fwd columns on full chronological df_classified for Tab 1 (4-in-1)
df_po = df_classified.sort_values('Processing_Order').copy()
for sk in ('rev', 'fwd'):
    p = df_po[f'{sk}_PCE_raw'].astype(float).copy()
    j = df_po[f'{sk}_Jsc_raw'].astype(float).copy()
    v = df_po[f'{sk}_Voc_raw'].astype(float).copy()
    f = df_po[f'{sk}_FF_raw'].astype(float).copy()
    if clamp_shorted:
        m = j <= 0.0
        p[m] = 0.0; j[m] = 0.0; v[m] = 0.0; f[m] = 0.0
    if omit_ff100:
        bf = f > 100.0
        j[bf] = np.nan; f[bf] = np.nan
    df_po[f'{sk}_PCE_clean'] = p
    df_po[f'{sk}_Jsc_clean'] = j
    df_po[f'{sk}_Voc_clean'] = v
    df_po[f'{sk}_FF_clean'] = f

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
# MAIN TABS (4 TABS)
# ==============================================================================
tab_po, tab_bp, tab_jv, tab_tbl = st.tabs([
    '🕒 측정순서 전체 (PO 4-in-1)',
    '📦 4-Panel Box Plot (PCE · Jsc · Voc · FF)',
    '📈 J-V Curves & Shunt Diagnostics',
    '📋 Summary · Excel · Veusz (.vsz)',
])

# ------------------------------------------------------------------------------
# TAB 1: CHRONOLOGICAL 4-IN-1 PROCESSING ORDER OVERVIEW (Script 2 upgrade!)
# ------------------------------------------------------------------------------
with tab_po:
    po_c1, po_c2, po_c3, po_c4 = st.columns([1.4, 1.0, 1.0, 1.2])
    with po_c1:
        po_engine = st.radio(
            '렌더링 방식',
            ['🌐 인터랙티브 Plotly (호버+HTML)', '🖨️ 논문용 Matplotlib (PNG·SVG·PDF)'],
            index=0,
            horizontal=True,
        )
    with po_c2:
        po_show_rev = st.checkbox('Reverse 표시', value=True, key='po_rev')
        po_show_fwd = st.checkbox('Forward 표시', value=True, key='po_fwd')
    with po_c3:
        po_only_sel = st.checkbox('선택 그룹만 보기 (체크 해제=전체 파일)', value=False, key='po_only_sel')
        po_use_filter = st.checkbox('이상치 범위 필터 (Voc 0.3~1.3, FF 20~90)', value=False, key='po_rng_filt')
    with po_c4:
        po_show_div = st.checkbox('그룹 경계 점선/헤더 표시', value=True, key='po_div')
        po_show_leg = st.checkbox('범례 표시', value=bool(cfg.get('show_legend', True)), key='po_leg')

    df_po_view = df_po[df_po['group'].isin(selected_groups)].copy() if po_only_sel else df_po.copy()
    if po_use_filter and not df_po_view.empty:
        mask_f = (
            (df_po_view['rev_Voc_clean'] >= 0.3) & (df_po_view['rev_Voc_clean'] <= 1.3) &
            (df_po_view['rev_FF_clean'] > 20.0) & (df_po_view['rev_FF_clean'] < 90.0) &
            (df_po_view['rev_Jsc_clean'] >= 0.0) & (df_po_view['rev_Jsc_clean'] <= 30.0)
        )
        df_po_view = df_po_view[mask_f].copy()

    with st.expander('📏 축 범위(PO / PCE / Jsc / Voc / FF) · 색상 · 범례 위치 · 제목 편집', expanded=False):
        pc1, pc2, pc3, pc4 = st.columns(4)
        with pc1:
            po_xmin_s = st.text_input('X min (PO #)', value='', placeholder='auto (1)', key='po_xmin')
            po_xmax_s = st.text_input('X max (PO #)', value='', placeholder='auto (N)', key='po_xmax')
        with pc2:
            po_rev_col = st.color_picker('Reverse 색상', value='#FF6B7A', key='po_rcol')
            po_fwd_col = st.color_picker('Forward 색상', value='#2EC4B6', key='po_fcol')
        with pc3:
            if po_engine.startswith('🌐'):
                po_leg_pos = st.selectbox('범례 위치 (Plotly)', ['top right', 'top center', 'top left', 'outside right', 'bottom center'], index=0)
                po_height = st.slider('대시보드 높이 (px)', 700, 1800, 1050, 50)
            else:
                po_leg_loc_m = st.selectbox('범례 위치 (Matplotlib)', LEGEND_LOCATIONS, index=0, key='po_mloc')
                po_mw = st.number_input('가로 (inch)', 8.0, 24.0, 14.5, 0.5, key='po_mw')
                po_mh = st.number_input('세로 (inch)', 6.0, 20.0, 12.0, 0.5, key='po_mh')
        with pc4:
            po_title = st.text_input('대시보드 제목', value='Chronological 4-in-1 Overview (Earliest → Latest)', key='po_title')
            po_msize = st.slider('마커 크기 (Plotly)', 4, 16, 8, 1)

        st.markdown('**4패널 Y축 범위 (비워두면 자동)**')
        po_ylims: Dict[str, Tuple[Optional[float], Optional[float]]] = {}
        pyc = st.columns(4)
        for yi, mk in enumerate(['PCE', 'Jsc', 'Voc', 'FF']):
            with pyc[yi]:
                y0_s = st.text_input(f'{mk} min', value='', placeholder='auto', key=f'po_y0_{mk}')
                y1_s = st.text_input(f'{mk} max', value='', placeholder='auto', key=f'po_y1_{mk}')
                po_ylims[mk] = (parse_opt_float(y0_s), parse_opt_float(y1_s))

    if df_po_view.empty:
        st.warning('필터 적용 후 표시할 데이터가 없습니다. 이상치 범위 필터를 해제해 보세요.')
    else:
        po_xr = (parse_opt_float(po_xmin_s), parse_opt_float(po_xmax_s))
        if po_engine.startswith('🌐'):
            pfig = render_chronological_4in1_plotly(
                df_all=df_po_view,
                cfg=cfg,
                show_rev=po_show_rev,
                show_fwd=po_show_fwd,
                rev_color=po_rev_col,
                fwd_color=po_fwd_col,
                marker_size=int(po_msize),
                show_group_dividers=po_show_div,
                x_range=po_xr,
                y_limits=po_ylims,
                title=po_title,
                show_legend=po_show_leg,
                legend_pos=po_leg_pos,
                height=int(po_height),
            )
            st.plotly_chart(pfig, use_container_width=True)
            html_bytes = pfig.to_html(include_plotlyjs='cdn', full_html=True).encode('utf-8')
            st.download_button(
                '⬇️ 인터랙티브 4-in-1 HTML 대시보드 다운로드 (기존 2번 스크립트 스타일)',
                data=html_bytes,
                file_name='Solar_Cell_4in1_Chronological_Dashboard.html',
                mime='text/html',
                use_container_width=True,
            )
        else:
            mfig = render_chronological_4in1_mpl(
                df_all=df_po_view,
                cfg=cfg,
                fig_size=(float(po_mw), float(po_mh)),
                show_rev=po_show_rev,
                show_fwd=po_show_fwd,
                rev_color=po_rev_col,
                fwd_color=po_fwd_col,
                show_group_dividers=po_show_div,
                x_range=po_xr,
                y_limits=po_ylims,
                title=po_title,
                show_legend=po_show_leg,
                legend_loc=po_leg_loc_m,
            )
            st.pyplot(mfig, use_container_width=True)
            md1, md2, md3 = st.columns(3)
            with md1:
                st.download_button(f'⬇️ PNG ({export_dpi} dpi)', fig_to_bytes(mfig, 'png', export_dpi), 'chronological_4in1.png', 'image/png', use_container_width=True)
            with md2:
                st.download_button('⬇️ SVG (편집용)', fig_to_bytes(mfig, 'svg', export_dpi), 'chronological_4in1.svg', 'image/svg+xml', use_container_width=True)
            with md3:
                st.download_button('⬇️ PDF (투고용)', fig_to_bytes(mfig, 'pdf', export_dpi), 'chronological_4in1.pdf', 'application/pdf', use_container_width=True)
            plt.close(mfig)

    # Quick PO-based J-V Overlay right below (just like Script 2 console input!)
    st.divider()
    with st.expander('🔍 Processing Order 번호로 J-V 곡선 바로 겹쳐보기 (예: 1-5, 8, 12~15)', expanded=False):
        poj1, poj2, poj3, poj4 = st.columns([2.0, 1.0, 1.0, 1.0])
        with poj1:
            po_input_txt = st.text_input('PO 번호/범위 입력', value='1-5', key='po_jv_txt')
        with poj2:
            po_jv_fwd = st.checkbox('Forward 점선', value=True, key='po_jv_fwd')
            po_jv_mpp = st.checkbox('MPP 별표(★)', value=True, key='po_jv_mpp')
        with poj3:
            po_jv_x0 = st.text_input('V min', value='-0.1', key='po_jv_x0')
            po_jv_x1 = st.text_input('V max', value='1.3', key='po_jv_x1')
        with poj4:
            po_jv_y0 = st.text_input('J min', value='-2.0', key='po_jv_y0')
            po_jv_y1 = st.text_input('J max', value='28.0', key='po_jv_y1')

        po_nums = parse_po_selection(po_input_txt)
        if po_nums:
            fig_po_jv = render_po_jv_overlay(
                records=records_classified,
                po_numbers=po_nums,
                cfg=cfg,
                show_forward=po_jv_fwd,
                show_mpp=po_jv_mpp,
                xlim=(parse_opt_float(po_jv_x0), parse_opt_float(po_jv_x1)),
                ylim=(parse_opt_float(po_jv_y0), parse_opt_float(po_jv_y1)),
            )
            st.pyplot(fig_po_jv, use_container_width=True)
            pj1, pj2, pj3 = st.columns(3)
            with pj1:
                st.download_button(f'⬇️ PNG ({export_dpi} dpi)', fig_to_bytes(fig_po_jv, 'png', export_dpi), 'po_jv_overlay.png', 'image/png', use_container_width=True)
            with pj2:
                st.download_button('⬇️ SVG', fig_to_bytes(fig_po_jv, 'svg', export_dpi), 'po_jv_overlay.svg', 'image/svg+xml', use_container_width=True)
            with pj3:
                st.download_button('⬇️ PDF', fig_to_bytes(fig_po_jv, 'pdf', export_dpi), 'po_jv_overlay.pdf', 'application/pdf', use_container_width=True)
            plt.close(fig_po_jv)

# ------------------------------------------------------------------------------
# TAB 2: 4-PANEL BOX PLOT
# ------------------------------------------------------------------------------
with tab_bp:
    c_top1, c_top2, c_top3, c_top4 = st.columns([1.2, 1.0, 1.0, 1.2])
    with c_top1:
        default_layout = '2x2' if len(selected_groups) <= 6 else '4x1'
        layout_choice = st.radio('배치 레이아웃', ['4x1', '2x2'], index=0 if default_layout == '4x1' else 1, horizontal=True)
    with c_top2:
        def_w = 15.0 if layout_choice == '4x1' else 12.2
        fig_w = st.number_input('가로 크기 (inch)', 5.0, 24.0, def_w, 0.5)
    with c_top3:
        def_h = 13.0 if layout_choice == '4x1' else 9.2
        fig_h = st.number_input('세로 크기 (inch)', 4.5, 22.0, def_h, 0.5)
    with c_top4:
        callout_opt = st.selectbox(
            '수치 배지 (max / avg)',
            ['패밀리별 최고만', '모든 그룹 표시', '숨김'],
            index=1 if len(selected_groups) <= 6 else 0,
        )
        callout_mode = {'패밀리별 최고만': 'best_per_family', '모든 그룹 표시': 'all', '숨김': 'none'}[callout_opt]

    with st.expander('📏 축 범위(Axis Range) · 범례(Legend) 위치/유무 · 제목/라벨 편집', expanded=False):
        bl1, bl2, bl3, bl4 = st.columns([1.0, 1.2, 1.2, 1.0])
        with bl1:
            bp_show_leg = st.checkbox('박스플롯 범례 표시', value=bool(cfg.get('show_legend', True)), key='bp_show_leg')
        with bl2:
            bp_leg_panel_opt = st.selectbox(
                '범례 배치 패널',
                ['자동 (auto)', 'Panel A (PCE)', 'Panel B (Jsc)', 'Panel C (Voc)', 'Panel D (FF)', '그림 최상단 바깥 (top)'],
                index=0,
            )
            bp_leg_panel = {
                '자동 (auto)': 'auto',
                'Panel A (PCE)': 'A',
                'Panel B (Jsc)': 'B',
                'Panel C (Voc)': 'C',
                'Panel D (FF)': 'D',
                '그림 최상단 바깥 (top)': 'top',
            }[bp_leg_panel_opt]
        with bl3:
            cur_bp_loc = cfg.get('legend_loc', 'upper right')
            bp_leg_loc = st.selectbox(
                '범례 세부 위치',
                LEGEND_LOCATIONS,
                index=LEGEND_LOCATIONS.index(cur_bp_loc) if cur_bp_loc in LEGEND_LOCATIONS else 0,
                key='bp_leg_loc',
            )
        with bl4:
            bp_x_pad = st.slider('X축 좌우 여백', 0.35, 1.20, 0.58, 0.05)

        st.divider()
        st.markdown('**PCE · Jsc · Voc · FF 개별 Y축 범위 & 스케일 (비워두면 자동)**')
        y_labels: Dict[str, str] = {}
        y_limits: Dict[str, Any] = {}
        y_scales: Dict[str, str] = {}
        yc = st.columns(4)
        for yi, (mk, dlbl) in enumerate([('PCE', 'PCE (%)'), ('Jsc', 'Jsc (mA/cm²)'), ('Voc', 'Voc (V)'), ('FF', 'FF (%)')]):
            with yc[yi]:
                y_labels[mk] = st.text_input(f'{mk} Y라벨', value=dlbl, key=f'ylbl_{mk}')
                ymin_s = st.text_input(f'{mk} Y min', value='', key=f'ymin_{mk}', placeholder='auto')
                ymax_s = st.text_input(f'{mk} Y max', value='', key=f'ymax_{mk}', placeholder='auto')
                y_scales[mk] = st.selectbox(f'{mk} 스케일', ['linear', 'log'], index=0, key=f'yscale_{mk}')
                y_limits[mk] = (parse_opt_float(ymin_s), parse_opt_float(ymax_s))

        st.divider()
        ct1, ct2 = st.columns(2)
        with ct1:
            bp_title = st.text_input('그래프 전체 제목', value=f'Device Performance Distribution ({scan_choice} Scan)')
            bp_xlabel = st.text_input('X축 제목 (4x1 하단)', value='Condition')
        with ct2:
            bp_footnote = st.text_input('하단 주석 (비워두면 숨김)', value=f'{scan_choice} scan | Style: {st.session_state["active_preset"]}')
            show_ohmic_25 = st.checkbox('FF 패널에 Ohmic 한계선 (25%) 표시', value=False)

        st.markdown('**X축 카테고리 표시 라벨 수정** (`\\n`으로 줄바꿈)')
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
        y_scales=y_scales,
        x_padding=float(bp_x_pad),
        show_ohmic_25=show_ohmic_25,
        callout_mode=callout_mode,
        footnote=bp_footnote,
        show_legend=bp_show_leg,
        legend_loc=bp_leg_loc,
        legend_panel=bp_leg_panel,
    )
    st.pyplot(fig_bp, use_container_width=True)

    d1, d2, d3, d4 = st.columns(4)
    with d1:
        st.download_button(f'⬇️ PNG ({export_dpi} dpi)', fig_to_bytes(fig_bp, 'png', export_dpi), f'boxplot_{scan_key}_{export_dpi}dpi.png', 'image/png', use_container_width=True)
    with d2:
        st.download_button('⬇️ SVG (PPT/Illustrator)', fig_to_bytes(fig_bp, 'svg', export_dpi), f'boxplot_{scan_key}.svg', 'image/svg+xml', use_container_width=True)
    with d3:
        st.download_button('⬇️ PDF (논문 투고용)', fig_to_bytes(fig_bp, 'pdf', export_dpi), f'boxplot_{scan_key}.pdf', 'application/pdf', use_container_width=True)
    with d4:
        st.download_button(
            '⬇️ Veusz 프로젝트 (.vsz)',
            generate_veusz_vsz_boxplot(df_clean, selected_groups, family_map, family_colors, cfg),
            f'boxplot_{scan_key}.vsz',
            'text/plain',
            use_container_width=True,
        )
    plt.close(fig_bp)

# ------------------------------------------------------------------------------
# TAB 3: J-V CURVES & SHUNT DIAGNOSTICS
# ------------------------------------------------------------------------------
with tab_jv:
    jv_mode = st.radio(
        '그래프 종류',
        ['Champion J-V 비교', '선택 그룹 전체 픽셀 J-V 그리드', 'Rsh vs Voc 션트 진단'],
        horizontal=True,
    )

    if jv_mode == 'Champion J-V 비교':
        default_champs = []
        for fam in unique_families:
            f_grps = [g for g in selected_groups if family_map[g] == fam]
            best_g = max(
                f_grps,
                key=lambda g: df_clean.loc[df_clean['group'] == g, 'PCE'].mean()
                if not df_clean.loc[df_clean['group'] == g, 'PCE'].empty else -1,
            )
            default_champs.append(best_g)
        jv_groups = st.multiselect('비교할 카테고리 선택', options=selected_groups, default=default_champs)

        with st.expander('📏 J-V 축 범위 · 범례 위치/유무 · 크기 · 제목/라벨 편집', expanded=True):
            ja1, ja2, ja3, ja4 = st.columns(4)
            with ja1:
                jv_xmin_s = st.text_input('X min (V)', value='-0.10', key='jv_xmin')
                jv_xmax_s = st.text_input('X max (V)', value='1.25', key='jv_xmax')
            with ja2:
                jv_ymin_s = st.text_input('Y min (mA/cm²)', value='-3.0', key='jv_ymin')
                jv_ymax_s = st.text_input('Y max (mA/cm²)', value='28.0', key='jv_ymax')
            with ja3:
                jv_show_leg = st.checkbox('범례 표시', value=bool(cfg.get('show_legend', True)), key='jv_show_leg')
                cur_jloc = cfg.get('legend_loc', 'upper right')
                jv_leg_loc = st.selectbox('범례 위치', LEGEND_LOCATIONS, index=LEGEND_LOCATIONS.index(cur_jloc) if cur_jloc in LEGEND_LOCATIONS else 0, key='jv_leg_loc')
                jv_leg_frame = st.checkbox('범례 테두리', value=bool(cfg.get('legend_frame', True)), key='jv_leg_frame')
                jv_leg_ncol = st.number_input('범례 열 개수', 1, 4, 1, 1, key='jv_leg_ncol')
            with ja4:
                show_fwd = st.checkbox('Forward 점선 표시', value=True, key='jv_fwd')
                show_scan_note = st.checkbox('Solid/Dashed 안내박스', value=True, key='jv_scan_note')
                jv_w = st.number_input('가로 (inch)', 4.0, 18.0, 8.8, 0.4, key='jv_w')
                jv_h = st.number_input('세로 (inch)', 3.5, 14.0, 5.8, 0.4, key='jv_h')

            jt1, jt2, jt3 = st.columns(3)
            with jt1:
                jv_title = st.text_input('그래프 제목', value='Champion J-V Curves', key='jv_title')
            with jt2:
                jv_xlabel = st.text_input('X축 라벨', value='Voltage (V)', key='jv_xlbl')
            with jt3:
                jv_ylabel = st.text_input('Y축 라벨', value='Current Density (mA/cm²)', key='jv_ylbl')

        if jv_groups:
            fig_jv = render_champion_jv_figure(
                records=records_classified,
                selected_groups=jv_groups,
                group_labels=group_labels,
                family_map=family_map,
                family_colors=family_colors,
                cfg=cfg,
                fig_size=(float(jv_w), float(jv_h)),
                title=jv_title,
                xlabel=jv_xlabel,
                ylabel=jv_ylabel,
                show_forward=show_fwd,
                xlim=(parse_opt_float(jv_xmin_s), parse_opt_float(jv_xmax_s)),
                ylim=(parse_opt_float(jv_ymin_s), parse_opt_float(jv_ymax_s)),
                show_legend=jv_show_leg,
                legend_loc=jv_leg_loc,
                legend_frame=jv_leg_frame,
                legend_ncol=int(jv_leg_ncol),
                show_scan_note=show_scan_note,
            )
            st.pyplot(fig_jv, use_container_width=True)
            e1, e2, e3, e4 = st.columns(4)
            with e1:
                st.download_button(f'⬇️ PNG ({export_dpi} dpi)', fig_to_bytes(fig_jv, 'png', export_dpi), 'champion_jv.png', 'image/png', use_container_width=True)
            with e2:
                st.download_button('⬇️ SVG (편집용)', fig_to_bytes(fig_jv, 'svg', export_dpi), 'champion_jv.svg', 'image/svg+xml', use_container_width=True)
            with e3:
                st.download_button('⬇️ PDF (투고용)', fig_to_bytes(fig_jv, 'pdf', export_dpi), 'champion_jv.pdf', 'application/pdf', use_container_width=True)
            with e4:
                st.download_button(
                    '⬇️ Veusz (.vsz)',
                    generate_veusz_vsz_jv(records_classified, jv_groups, family_map, family_colors, cfg),
                    'champion_jv.vsz',
                    'text/plain',
                    use_container_width=True,
                )
            plt.close(fig_jv)

    elif jv_mode == '선택 그룹 전체 픽셀 J-V 그리드':
        with st.expander('📏 그리드 축 범위 · 서브플롯 범례 · 레이아웃 편집', expanded=True):
            gg1, gg2, gg3, gg4 = st.columns(4)
            with gg1:
                g_xmin_s = st.text_input('X min (V)', value='-0.10', key='g_xmin')
                g_xmax_s = st.text_input('X max (V)', value='1.25', key='g_xmax')
            with gg2:
                g_ymin_s = st.text_input('Y min (mA/cm²)', value='-4.0', key='g_ymin')
                g_ymax_s = st.text_input('Y max (mA/cm²)', value='28.0', key='g_ymax')
            with gg3:
                g_show_leg = st.checkbox('서브플롯 범례 표시', value=bool(cfg.get('show_legend', True)), key='g_show_leg')
                inner_locs = [l for l in LEGEND_LOCATIONS if not l.startswith('outside')]
                g_leg_loc = st.selectbox('서브플롯 범례 위치', inner_locs, index=0, key='g_leg_loc')
                g_fwd = st.checkbox('Forward 점선 표시', value=True, key='grid_fwd')
            with gg4:
                g_ncols = st.slider('가로 열 개수', 1, 5, min(4, len(selected_groups)))
                g_pw = st.number_input('서브플롯 가로 (in)', 2.5, 6.5, 4.2, 0.2)
                g_ph = st.number_input('서브플롯 세로 (in)', 2.2, 5.5, 3.4, 0.2)
            g_title = st.text_input('그리드 전체 제목', value='Individual Pixel J-V Curves by Group', key='g_title')

        fig_grid = render_all_jv_grid_figure(
            records=records_classified,
            ordered_groups=selected_groups,
            family_map=family_map,
            family_colors=family_colors,
            cfg=cfg,
            ncols=g_ncols,
            show_forward=g_fwd,
            xlim=(parse_opt_float(g_xmin_s), parse_opt_float(g_xmax_s)),
            ylim=(parse_opt_float(g_ymin_s), parse_opt_float(g_ymax_s)),
            title=g_title,
            show_legend=g_show_leg,
            legend_loc=g_leg_loc,
            panel_size=(float(g_pw), float(g_ph)),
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
        with st.expander('📏 Rsh–Voc 축 범위 · 스케일 · 범례 · 기준선 편집', expanded=True):
            ra1, ra2, ra3, ra4 = st.columns(4)
            with ra1:
                r_xmin_s = st.text_input('X min (Rsh, Ω·cm²)', value='', placeholder='auto', key='r_xmin')
                r_xmax_s = st.text_input('X max (Rsh, Ω·cm²)', value='', placeholder='auto', key='r_xmax')
                r_xscale = st.selectbox('X축 스케일', ['log', 'linear'], index=0, key='r_xscale')
            with ra2:
                r_ymin_s = st.text_input('Y min (Voc, V)', value='', placeholder='auto', key='r_ymin')
                r_ymax_s = st.text_input('Y max (Voc, V)', value='', placeholder='auto', key='r_ymax')
                shunt_cut = st.number_input('션트 기준선 (0=숨김)', 0.0, 500.0, 30.0, 5.0)
            with ra3:
                r_show_leg = st.checkbox('범례 표시', value=bool(cfg.get('show_legend', True)), key='r_show_leg')
                r_leg_loc = st.selectbox('범례 위치', LEGEND_LOCATIONS, index=LEGEND_LOCATIONS.index('lower right'), key='r_leg_loc')
                r_leg_frame = st.checkbox('범례 테두리', value=bool(cfg.get('legend_frame', True)), key='r_leg_frame')
                r_leg_ncol = st.number_input('범례 열 개수', 1, 4, 1, 1, key='r_leg_ncol')
            with ra4:
                r_cut_lbl = st.checkbox('기준선 텍스트 표시', value=True, key='r_cut_lbl')
                r_w = st.number_input('가로 (inch)', 4.0, 16.0, 8.4, 0.4, key='r_w')
                r_h = st.number_input('세로 (inch)', 3.5, 12.0, 5.6, 0.4, key='r_h')

            rt1, rt2, rt3 = st.columns(3)
            with rt1:
                rsh_title = st.text_input('진단 그래프 제목', value='Shunt Resistance (Rsh) vs. Voc', key='rsh_title')
            with rt2:
                rsh_xlabel = st.text_input('X축 라벨', value='Estimated Shunt Resistance near 0 V, Rsh (Ω·cm²)', key='rsh_xlbl')
            with rt3:
                rsh_ylabel = st.text_input('Y축 라벨', value='Open-Circuit Voltage, Voc (V)', key='rsh_ylbl')

        fig_rsh = render_rsh_voc_figure(
            df=df_clean,
            ordered_groups=selected_groups,
            family_map=family_map,
            family_colors=family_colors,
            cfg=cfg,
            fig_size=(float(r_w), float(r_h)),
            shunt_threshold=float(shunt_cut),
            title=rsh_title,
            xlabel=rsh_xlabel,
            ylabel=rsh_ylabel,
            xscale=r_xscale,
            xlim=(parse_opt_float(r_xmin_s), parse_opt_float(r_xmax_s)),
            ylim=(parse_opt_float(r_ymin_s), parse_opt_float(r_ymax_s)),
            show_legend=r_show_leg,
            legend_loc=r_leg_loc,
            legend_frame=r_leg_frame,
            legend_ncol=int(r_leg_ncol),
            show_cutoff_label=r_cut_lbl,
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

# ------------------------------------------------------------------------------
# TAB 4: SUMMARY TABLE + ORIGIN WIDE EXCEL + VEUSZ (.vsz)
# ------------------------------------------------------------------------------
with tab_tbl:
    st.subheader(f'카테고리별 요약 통계 ({scan_choice} Scan)')
    sum_rows = []
    for idx, g in enumerate(selected_groups, 1):
        sub = df_clean[df_clean['group'] == g]
        sum_rows.append({
            '#': idx,
            'Category': g,
            'Family': family_map[g],
            'n': len(sub),
            'PO Range': f"{int(sub['Processing_Order'].min())}~{int(sub['Processing_Order'].max())}" if not sub.empty else '',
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

    st.markdown('### 📦 OriginPro / Veusz / Excel 통합 내보내기')
    wide_xl_bytes = generate_origin_wide_excel(
        df_all=df_classified,
        ordered_groups=selected_groups,
        clamp_shorted=clamp_shorted,
        omit_ff_over_100=omit_ff100,
    )
    vsz_bp_bytes = generate_veusz_vsz_boxplot(df_clean, selected_groups, family_map, family_colors, cfg)

    ec1, ec2, ec3 = st.columns(3)
    with ec1:
        st.download_button(
            '⬇️ Origin/Veusz 통합 Excel (.xlsx) [RS/FS Wide + 전체표]',
            data=wide_xl_bytes,
            file_name='Solar_Cell_Results_and_Origin_Wide.xlsx',
            mime='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',
            use_container_width=True,
        )
    with ec2:
        st.download_button(
            '⬇️ Veusz 네이티브 프로젝트 (.vsz) [4패널 Boxplot]',
            data=vsz_bp_bytes,
            file_name=f'jv_boxplot_{scan_key}.vsz',
            mime='text/plain',
            use_container_width=True,
        )
    with ec3:
        st.download_button(
            '⬇️ 요약 통계 CSV',
            data=sdf.to_csv(index=False).encode('utf-8-sig'),
            file_name=f'jv_summary_{scan_key}.csv',
            mime='text/csv',
            use_container_width=True,
        )

    st.subheader('전체 측정 순서(Processing Order) 픽셀 상세')
    pix_cols = ['Processing_Order', 'group', 'family', 'cell', 'file', 'time_str', 'scan_rate', 'PCE', 'Jsc', 'Voc', 'FF', 'Rs', 'Rsh', 'HI_pct', 'glitch']
    pix_df = df_clean[df_clean['group'].isin(selected_groups)].sort_values('Processing_Order')[pix_cols].copy()
    st.dataframe(pix_df, hide_index=True, use_container_width=True)
