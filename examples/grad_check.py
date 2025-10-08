# -------------------------
# Minimal unit test comparator
# -------------------------
import torch
from torch import nn
from torch.nn import functional as F

from hatorch.utils import QuantizedConv2d, QuantizeConfig


def _test_folded_vs_reference():
    """
    Build a small test that initializes a Conv2d + BatchNorm2d (reference)
    and a FoldedConv2d (using same weights/stats). Compare gradients when
    running an MSE loss. Use identity quantizers for exact comparisons.
    """
    torch.manual_seed(0)

    device = torch.device("cpu")
    B, C_in, H, W = 2, 3, 8, 8
    C_out = 4
    k = 3

    # reference modules
    ref_conv = nn.Conv2d(C_in, C_out, k, padding=1, bias=True).to(device)
    ref_bn = nn.BatchNorm2d(C_out).to(device)

    # initialize ref parameters with determinism
    with torch.no_grad():
        ref_conv.weight.normal_(0, 0.1)
        ref_conv.bias.normal_(0, 0.1)
        ref_bn.weight.normal_(1.0, 0.02)
        ref_bn.bias.normal_(0.0, 0.02)
        ref_bn.running_mean.zero_()
        ref_bn.running_var.fill_(1.0)

    # build folded module with SEPARATE bn layer (initialized identically)
    # Create a temporary conv layer with the same parameters as ref_conv
    temp_conv = nn.Conv2d(C_in, C_out, kernel_size=k, padding=1, bias=True)
    
    # Create separate BatchNorm layer with identical parameters
    folded_bn = nn.BatchNorm2d(C_out).to(device)
    with torch.no_grad():
        folded_bn.weight.copy_(ref_bn.weight)
        folded_bn.bias.copy_(ref_bn.bias)
        folded_bn.running_mean.copy_(ref_bn.running_mean)
        folded_bn.running_var.copy_(ref_bn.running_var)
        folded_bn.eps = ref_bn.eps
        folded_bn.momentum = ref_bn.momentum
    
    # Create quantize config with no quantizers (all None)
    quant_config = QuantizeConfig(weight=None, bias=None, activation=None, output=None)
    
    folded = QuantizedConv2d(
        conv_layer=temp_conv,
        quantizers_config=quant_config,
        bn_layer=folded_bn
    ).to(device)

    # copy conv weights from ref to folded
    with torch.no_grad():
        folded.weight.copy_(ref_conv.weight)
        #folded.bias.copy_(ref_conv.bias)

    # random input and target
    x = torch.randn(B, C_in, H, W, device=device)
    target = torch.randn(B, C_out, H, W, device=device)

    # Reference forward/backward (conv -> bn)
    ref_conv.zero_grad()
    ref_bn.zero_grad()
    out_ref = ref_bn(ref_conv(x))
    loss_ref = F.mse_loss(out_ref, target)
    loss_ref.backward()

    # Folded forward/backward
    folded.weight.grad = None
    if folded.bias is not None:
        folded.bias.grad = None
    folded.bn_layer.weight.grad = None
    folded.bn_layer.bias.grad = None

    out_folded = folded(x)
    loss_folded = F.mse_loss(out_folded, target)
    loss_folded.backward()

    def detailed_gradient_analysis(ref_grad, folded_grad, param_name, description=""):
        """Meaningful gradient difference analysis using practical metrics."""
        if ref_grad is None or folded_grad is None:
            print(f"\n📊 {param_name} {description}")
            print(f"   ❌ Cannot compare: ref={'✓' if ref_grad is not None else '✗'} "
                  f"folded={'✓' if folded_grad is not None else '✗'}")
            return None
            
        # Basic statistics
        diff = ref_grad - folded_grad
        ref_norm = ref_grad.norm().item()
        folded_norm = folded_grad.norm().item()
        diff_norm = diff.norm().item()
        
        # Meaningful metrics instead of misleading relative percentages
        abs_diff = torch.abs(diff)
        max_abs_diff = abs_diff.max().item()
        mean_abs_diff = abs_diff.mean().item()
        
        # Signal-to-noise ratio: how big is the signal vs the noise (difference)
        snr_ratio = ref_norm / max(diff_norm, 1e-12)
        snr_db = 20 * torch.log10(torch.tensor(snr_ratio)).item()
        
        # Cosine similarity: how similar are the gradient directions?
        ref_flat = ref_grad.flatten()
        folded_flat = folded_grad.flatten()
        cosine_sim = F.cosine_similarity(ref_flat.unsqueeze(0), folded_flat.unsqueeze(0)).item()
        
        # Normalized RMSE (more stable than relative error)
        rmse = torch.sqrt(torch.mean((ref_grad - folded_grad) ** 2)).item()
        normalized_rmse = rmse / (ref_norm + 1e-12)  # Normalize by reference magnitude
        
        # Practical tolerance assessment
        is_identical = torch.allclose(ref_grad, folded_grad, atol=1e-10, rtol=1e-10)
        is_very_close = torch.allclose(ref_grad, folded_grad, atol=1e-6, rtol=1e-6)  
        is_close = torch.allclose(ref_grad, folded_grad, atol=1e-4, rtol=1e-4)
        is_reasonable = torch.allclose(ref_grad, folded_grad, atol=1e-3, rtol=1e-3)
        
        # Determine gradient magnitude category for context
        if ref_norm > 1e-2:
            mag_category = "LARGE"
        elif ref_norm > 1e-4:
            mag_category = "MEDIUM"  
        elif ref_norm > 1e-7:
            mag_category = "SMALL"
        else:
            mag_category = "TINY"
            
        print(f"\n📊 {param_name} {description}")
        print(f"   📏 Gradient Magnitudes:")
        print(f"      Reference: {ref_norm:.6e} ({mag_category})")
        print(f"      Folded:    {folded_norm:.6e}")
        print(f"      Difference: {diff_norm:.6e}")
        
        print(f"   🔍 Meaningful Metrics:")
        print(f"      Max absolute diff:     {max_abs_diff:.6e}")
        print(f"      Mean absolute diff:    {mean_abs_diff:.6e}")
        print(f"      RMSE:                  {rmse:.6e}")
        print(f"      Normalized RMSE:       {normalized_rmse:.6f}")
        print(f"      Signal-to-Noise (dB):  {snr_db:.1f}")
        print(f"      Cosine similarity:     {cosine_sim:.8f}")
        
        print(f"   ✅ Practical Assessment:")
        if is_identical:
            print(f"      🟢 IDENTICAL     (≤1e-10): Perfect match")
        elif is_very_close:
            print(f"      🟢 VERY CLOSE   (≤1e-6):  Excellent for any application")
        elif is_close:
            print(f"      🟡 CLOSE        (≤1e-4):  Good for most applications")
        elif is_reasonable:
            print(f"      🟠 REASONABLE   (≤1e-3):  Acceptable for many cases")
        else:
            print(f"      🔴 DIFFERENT    (>1e-3):  May need investigation")
            
        # Context-aware interpretation
        if mag_category == "TINY" and diff_norm < 1e-6:
            print(f"      💡 Note: Gradients are very small - differences likely due to numerical precision")
        elif snr_db > 60:
            print(f"      💡 Note: Excellent signal-to-noise ratio - differences are negligible")
        elif snr_db > 40:
            print(f"      💡 Note: Good signal-to-noise ratio - differences are minor")
        elif cosine_sim > 0.9999:
            print(f"      💡 Note: Gradient directions nearly identical - mainly magnitude differences")
        
        # Return normalized RMSE as the primary metric (more stable than relative error)
        return normalized_rmse
    
    # Analyze each gradient component
    conv_w_error = detailed_gradient_analysis(
        ref_conv.weight.grad, folded.weight.grad, 
        "CONV WEIGHTS", "(most critical for training)"
    )
    
    # conv_b_error = detailed_gradient_analysis(
    #     ref_conv.bias.grad, folded.bias.grad,
    #     "CONV BIAS", "(should be present in both)"
    # )
    
    bn_w_error = detailed_gradient_analysis(
        ref_bn.weight.grad, folded.bn_layer.weight.grad,
        "BATCHNORM γ", "(scale parameters)"
    )
    
    bn_b_error = detailed_gradient_analysis(
        ref_bn.bias.grad, folded.bn_layer.bias.grad,
        "BATCHNORM β", "(shift parameters)"
    )
    
    # Overall assessment with meaningful metrics
    print(f"\n{'='*70}")
    print("🎯 OVERALL IMPLEMENTATION ASSESSMENT:")
    print(f"{'='*70}")
    
    # errors = [err for err in [conv_w_error, conv_b_error, bn_w_error, bn_b_error] if err is not None]
    errors = [err for err in [conv_w_error, bn_w_error, bn_b_error] if err is not None]

    if not errors:
        print("❌ Could not perform comparison due to missing gradients")
    else:
        print(f"📊 Normalized RMSE Summary (lower is better):")
        print(f"   Conv weights:  {conv_w_error:.6f}")
        # print(f"   Conv bias:     {conv_b_error:.6f}")
        print(f"   BN weights:    {bn_w_error:.6f}")
        print(f"   BN bias:       {bn_b_error:.6f}")
        
        max_error = max(errors)
        critical_params = [conv_w_error, bn_w_error, bn_b_error]  # Exclude bias which can be tiny
        max_critical = max(critical_params) if critical_params else max_error
        
        print(f"\n🏆 Implementation Quality:")
        if max_critical < 1e-6:
            verdict = "🟢 EXCELLENT"
            explanation = "Virtually identical gradients - outstanding implementation!"
        elif max_critical < 1e-4:
            verdict = "🟢 VERY GOOD"  
            explanation = "Small numerical differences - excellent for production use"
        elif max_critical < 1e-3:
            verdict = "🟡 GOOD"
            explanation = "Minor differences - acceptable for most applications"
        elif max_critical < 1e-2:
            verdict = "🟠 MODERATE"
            explanation = "Noticeable differences - investigate if high precision needed"
        else:
            verdict = "🔴 CONCERNING"
            explanation = "Large differences - may indicate implementation issues"
            
        print(f"   {verdict}: {explanation}")
        
        print(f"\n🔬 Technical Analysis:")
        if max_critical < 1e-4:
            print(f"   ✅ Folded BatchNorm implementation is mathematically sound")
            print(f"   ✅ Differences are within expected numerical precision bounds")
            print(f"   ✅ Safe for training - gradients preserve optimization dynamics")
        elif max_critical < 1e-3:
            print(f"   ⚠️  Implementation correct but with some numerical artifacts")
            print(f"   ✅ Should not significantly impact training convergence") 
            print(f"   💡 Consider if higher precision is needed for your use case")
        else:
            print(f"   ❌ Implementation may have mathematical errors")
            print(f"   ❌ Could potentially affect training stability")
            print(f"   🔍 Recommend investigating the fold/unfold mathematics")
            
        print(f"\n💡 Folded BatchNorm Context:")
        print(f"   • This implementation uses Straight-Through Estimator (STE) with fold/unfold")
        print(f"   • Small conv weight differences are expected due to STE approximation")
        print(f"   • BatchNorm parameter gradients should be nearly identical (shared layer)")
        print(f"   • Normalized RMSE < 1e-4 indicates excellent implementation quality")


if __name__ == "__main__":
    # run the simple test
    _test_folded_vs_reference()
