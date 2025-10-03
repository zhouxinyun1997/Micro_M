#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
微生物-代谢物关联分析

"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import spearmanr
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')


def load_and_analyze():
    """加载数据并进行分析"""
    print("微生物-代谢物关联分析 (output版本)")
    print("=" * 60)
    print("加载更新后的数据...")
    
    # 加载数据
    microbes = pd.read_csv('germ.CSV', index_col=0)
    metabolites = pd.read_csv('metabo.CSV', index_col=0)
    
    print(f"微生物数据: {microbes.shape[0]}个微生物, {microbes.shape[1]}个样本")
    print(f"代谢物数据: {metabolites.shape[0]}个代谢物, {metabolites.shape[1]}个样本")
    print(f"总的可能关联对: {microbes.shape[0] * metabolites.shape[0]} 对")
    
    print("\n 数据概况:")
    print("微生物种类:", list(microbes.index))
    print("代谢物种类:", list(metabolites.index))
    
    min_samples = min(microbes.shape[1], metabolites.shape[1])
    microbes = microbes.iloc[:, :min_samples]
    metabolites = metabolites.iloc[:, :min_samples]
    
    sample_names = [f"Sample_{i+1}" for i in range(min_samples)]
    microbes.columns = sample_names
    metabolites.columns = sample_names
    
    print("\n 计算Spearman相关性...")
    
    # 计算相关性矩阵
    n_microbes = len(microbes)
    n_metabolites = len(metabolites)
    
    correlations = np.zeros((n_microbes, n_metabolites))
    p_values = np.zeros((n_microbes, n_metabolites))
    
    for i, microbe in enumerate(microbes.index):
        for j, metabolite in enumerate(metabolites.index):
            corr, p_val = spearmanr(microbes.loc[microbe], metabolites.loc[metabolite])
            correlations[i, j] = corr
            p_values[i, j] = p_val
    
    corr_df = pd.DataFrame(correlations, index=microbes.index, columns=metabolites.index)
    p_df = pd.DataFrame(p_values, index=microbes.index, columns=metabolites.index)
    
    print("相关性计算完成")
    
    thresholds = [
        (0.05, 0.3, "严格"),
        (0.1, 0.2, "宽松"),
        (0.2, 0.15, "非常宽松"),
        (0.3, 0.1, "极宽松")
    ]
    
    print("\n 使用不同阈值筛选关联:")
    results = {}
    
    for alpha, min_corr, name in thresholds:
        significant = []
        for microbe in corr_df.index:
            for metabolite in corr_df.columns:
                corr = corr_df.loc[microbe, metabolite]
                p_val = p_df.loc[microbe, metabolite]
                
                if p_val < alpha and abs(corr) >= min_corr:
                    significant.append({
                        '微生物': microbe,
                        '代谢物': metabolite,
                        '相关系数': corr,
                        'P值': p_val,
                        '关联类型': '正相关' if corr > 0 else '负相关'
                    })
        
        sig_df = pd.DataFrame(significant)
        results[name] = sig_df
        print(f"  {name}阈值 (p < {alpha}, |r| >= {min_corr}): {len(sig_df)} 个关联")
    
    return microbes, metabolites, corr_df, p_df, results

def create_comprehensive_visualizations(microbes, metabolites, corr_df, p_df, results):
    """创建全面的可视化"""
    print("\n 生成可视化图表...")
    
    output_dir = Path('output')
    output_dir.mkdir(exist_ok=True)
    
    # 1. 相关性热图
    plt.figure(figsize=(20, 12))
    sns.heatmap(corr_df, cmap='RdBu_r', center=0, 
                annot=False, fmt='.2f', cbar_kws={'label': 'Spearman相关系数'})
    plt.title('完整微生物-代谢物相关性热图 (output)', fontsize=16)
    plt.xlabel('代谢物', fontsize=12)
    plt.ylabel('微生物', fontsize=12)
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig(output_dir / '完整相关性热图.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # 2. 宽松阈值热图
    plt.figure(figsize=(20, 12))
    mask = (p_df >= 0.1) | (abs(corr_df) < 0.2)
    sns.heatmap(corr_df, mask=mask, cmap='RdBu_r', center=0, 
                annot=True, fmt='.3f', cbar_kws={'label': 'Spearman相关系数'})
    plt.title('宽松阈值相关性热图 (output)\n(p < 0.1, |r| >= 0.2)', fontsize=16)
    plt.xlabel('代谢物', fontsize=12)
    plt.ylabel('微生物', fontsize=12)
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig(output_dir / '宽松阈值热图.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # 3. 非常宽松阈值热图
    plt.figure(figsize=(20, 12))
    mask_loose = (p_df >= 0.2) | (abs(corr_df) < 0.15)
    sns.heatmap(corr_df, mask=mask_loose, cmap='RdBu_r', center=0, 
                annot=True, fmt='.3f', cbar_kws={'label': 'Spearman相关系数'})
    plt.title('非常宽松阈值相关性热图 (output)\n(p < 0.2, |r| >= 0.15)', fontsize=16)
    plt.xlabel('代谢物', fontsize=12)
    plt.ylabel('微生物', fontsize=12)
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig(output_dir / '非常宽松阈值热图.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # 4. 相关系数分布直方图
    plt.figure(figsize=(12, 8))
    
    all_corr = corr_df.values.flatten()
    all_corr = all_corr[~np.isnan(all_corr)]
    
    plt.hist(all_corr, bins=50, alpha=0.7, color='lightblue', 
             edgecolor='black', label=f'所有关联 (n={len(all_corr)})')
    
    plt.axvline(0.15, color='green', linestyle='--', alpha=0.7, label='r = 0.15')
    plt.axvline(-0.15, color='green', linestyle='--', alpha=0.7)
    plt.axvline(0.2, color='orange', linestyle='--', alpha=0.7, label='r = 0.2')
    plt.axvline(-0.2, color='orange', linestyle='--', alpha=0.7)
    plt.axvline(0.3, color='red', linestyle='--', alpha=0.7, label='r = 0.3')
    plt.axvline(-0.3, color='red', linestyle='--', alpha=0.7)
    plt.axvline(0, color='black', linestyle='-', alpha=0.5)
    
    plt.title('微生物-代谢物相关系数分布 (output)', fontsize=14)
    plt.xlabel('Spearman相关系数')
    plt.ylabel('频数')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_dir / '相关系数分布.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # 5. P值分布
    plt.figure(figsize=(12, 8))
    all_p = p_df.values.flatten()
    all_p = all_p[~np.isnan(all_p)]
    
    plt.hist(all_p, bins=50, alpha=0.7, color='lightgreen', edgecolor='black')
    plt.axvline(0.05, color='red', linestyle='--', alpha=0.7, label='p = 0.05')
    plt.axvline(0.1, color='orange', linestyle='--', alpha=0.7, label='p = 0.1')
    plt.axvline(0.2, color='green', linestyle='--', alpha=0.7, label='p = 0.2')
    
    plt.title('P值分布 (output)', fontsize=14)
    plt.xlabel('P值')
    plt.ylabel('频数')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_dir / 'P值分布.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # 6. 关联统计图
    for threshold_name in ['宽松', '非常宽松', '极宽松']:
        if threshold_name in results and len(results[threshold_name]) > 0:
            sig_df = results[threshold_name]
            
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
            
            # 每个微生物的关联数
            microbe_counts = sig_df['微生物'].value_counts()
            microbe_counts.plot(kind='bar', ax=ax1, color='skyblue')
            ax1.set_title(f'每个微生物的关联数量 ({threshold_name}阈值)', fontsize=12)
            ax1.set_xlabel('微生物')
            ax1.set_ylabel('关联数量')
            ax1.tick_params(axis='x', rotation=45)
            
            # 每个代谢物的关联数
            metabolite_counts = sig_df['代谢物'].value_counts()
            metabolite_counts.plot(kind='bar', ax=ax2, color='lightcoral')
            ax2.set_title(f'每个代谢物的关联数量 ({threshold_name}阈值)', fontsize=12)
            ax2.set_xlabel('代谢物')
            ax2.set_ylabel('关联数量')
            ax2.tick_params(axis='x', rotation=45)
            
            plt.tight_layout()
            plt.savefig(output_dir / f'{threshold_name}阈值关联统计.png', dpi=300, bbox_inches='tight')
            plt.close()
            break 
    
    print(f" 图表已保存到 {output_dir}/")

def generate_comprehensive_report(microbes, metabolites, corr_df, p_df, results):
    """分析报告"""
    
    output_dir = Path('output')
    report_file = output_dir / 'report.txt'
    
    with open(report_file, 'w', encoding='utf-8') as f:
        f.write("微生物-代谢物关联分析报告 (output版本)\n")
        f.write("=" * 60 + "\n\n")
        
        # 基本统计信息
        f.write("1. 数据基本信息\n")
        f.write("-" * 30 + "\n")
        f.write(f"微生物种类: {len(microbes)} 种\n")
        f.write(f"代谢物种类: {len(metabolites)} 种\n")
        f.write(f"样本数量: {microbes.shape[1]} 个\n")
        f.write(f"总的可能关联对: {len(microbes) * len(metabolites)} 对\n\n")
        
        # 微生物列表
        f.write("微生物列表:\n")
        for i, microbe in enumerate(microbes.index, 1):
            f.write(f"  {i:2d}. {microbe}\n")
        f.write("\n")
        
        # 代谢物列表
        f.write("代谢物列表:\n")
        for i, metabolite in enumerate(metabolites.index, 1):
            f.write(f"  {i:2d}. {metabolite}\n")
        f.write("\n")
        
        # 相关系数统计
        all_corr = corr_df.values.flatten()
        all_corr = all_corr[~np.isnan(all_corr)]
        
        
        for name, sig_df in results.items():
            f.write(f"{name}阈值结果:\n")
            f.write(f"  显著关联数量: {len(sig_df)} 对\n")
            
            if len(sig_df) > 0:
                pos_corr = (sig_df['相关系数'] > 0).sum()
                neg_corr = (sig_df['相关系数'] < 0).sum()
                f.write(f"  正相关: {pos_corr} 对 ({pos_corr/len(sig_df):.1%})\n")
                f.write(f"  负相关: {neg_corr} 对 ({neg_corr/len(sig_df):.1%})\n")
                f.write(f"  平均|相关系数|: {np.mean(np.abs(sig_df['相关系数'])):.3f}\n")
            f.write("\n")
        
        # 最强关联（选择第一个有数据的阈值）
        for threshold_name in ['宽松', '非常宽松', '极宽松']:
            if threshold_name in results and len(results[threshold_name]) > 0:
                f.write(f"4. 最强关联 ({threshold_name}阈值, Top 20)\n")
                f.write("-" * 30 + "\n")
                top_20 = results[threshold_name].nlargest(min(20, len(results[threshold_name])), '相关系数')
                for i, (_, row) in enumerate(top_20.iterrows(), 1):
                    f.write(f"{i:2d}. {row['微生物']} <-> {row['代谢物']}\n")
                    f.write(f"     相关系数: {row['相关系数']:.4f}, P值: {row['P值']:.3e}\n")
                f.write("\n")
                break
        
        # 微生物详细统计
        for threshold_name in ['宽松', '非常宽松', '极宽松']:
            if threshold_name in results and len(results[threshold_name]) > 0:
                f.write(f"5. 微生物详细关联统计 ({threshold_name}阈值)\n")
                f.write("-" * 30 + "\n")
                microbe_stats = results[threshold_name].groupby('微生物').agg({
                    '相关系数': ['count', 'mean', lambda x: (x > 0).sum(), lambda x: (x < 0).sum(), 
                               lambda x: np.max(np.abs(x))]
                }).round(4)
                
                for microbe in microbe_stats.index:
                    count = int(microbe_stats.loc[microbe, ('相关系数', 'count')])
                    mean_corr = microbe_stats.loc[microbe, ('相关系数', 'mean')]
                    pos_count = int(microbe_stats.loc[microbe, ('相关系数', '<lambda_0>')])
                    neg_count = int(microbe_stats.loc[microbe, ('相关系数', '<lambda_1>')])
                    max_abs_corr = microbe_stats.loc[microbe, ('相关系数', '<lambda_2>')]
                    
                    f.write(f"{microbe}:\n")
                    f.write(f"  总关联数: {count}, 平均相关系数: {mean_corr:.4f}\n")
                    f.write(f"  正相关: {pos_count}, 负相关: {neg_count}\n")
                    f.write(f"  最强关联系数: {max_abs_corr:.4f}\n\n")
                break
        
        f.write(f"分析完成时间: {pd.Timestamp.now()}\n")
    

def save_all_results(corr_df, p_df, results):
    """保存结果"""
    
    output_dir = Path('output')
    
    # 保存基础矩阵
    corr_df.to_csv(output_dir / '完整相关性矩阵.csv', encoding='utf-8-sig')
    p_df.to_csv(output_dir / '完整P值矩阵.csv', encoding='utf-8-sig')
    
    # 保存不同阈值的结果
    for name, sig_df in results.items():
        if len(sig_df) > 0:
            filename = f'{name}阈值_显著关联.csv'
            sig_df.to_csv(output_dir / filename, index=False, encoding='utf-8-sig')

def main():
    """主函数"""
    # 执行分析
    microbes, metabolites, corr_df, p_df, results = load_and_analyze()
    
    # 创建可视化
    create_comprehensive_visualizations(microbes, metabolites, corr_df, p_df, results)
    
    # 生成报告
    generate_comprehensive_report(microbes, metabolites, corr_df, p_df, results)
    
    # 保存结果
    save_all_results(corr_df, p_df, results)
    
    print("\n 分析完成!")

if __name__ == "__main__":

    main() 
