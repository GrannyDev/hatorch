"""
LSQ+ Zero Point Folding Demonstration

This program demonstrates that the zero point (z) of affine quantized activations 
can be folded into the bias term in convolution operations.

The transformation:
    (sw*W) * (sa*A+z) + B = sw * sa * (W * A) + B + sw*W*z

Where:
    - W: weight tensor
    - A: activation tensor
    - sw: weight scale
    - sa: activation scale
    - z: activation zero point (scalar)
    - B: bias tensor
    - *: convolution operation
"""

import torch
import torch.nn.functional as F


def demonstrate_zero_point_folding_conv2d(per_channel_weights=False):
    """
    Demonstrates zero point folding for 2D convolution.
    
    The key insight is that sw*W*z means element-wise multiplication of W by (sw*z),
    and when this is convolved with a tensor of ones (same shape as input), it gives
    the per-output-channel contribution that can be added to the bias.
    
    Args:
        per_channel_weights: If True, uses per-channel weight scales instead of a scalar.
    """
    print("=" * 80)
    if per_channel_weights:
        print("Zero Point Folding Demonstration for Conv2D (Per-Channel Weight Scales)")
    else:
        print("Zero Point Folding Demonstration for Conv2D (Scalar Weight Scale)")
    print("=" * 80)
    
    # Setup parameters
    batch_size = 2
    in_channels = 3
    out_channels = 4
    kernel_size = 3
    input_height, input_width = 8, 8
    
    # Create random weights and activations
    torch.manual_seed(42)
    W = torch.randn(out_channels, in_channels, kernel_size, kernel_size)
    A = torch.randn(batch_size, in_channels, input_height, input_width)
    B = torch.randn(out_channels)
    
    # Quantization parameters
    if per_channel_weights:
        # Per-channel weight scales: one scale per output channel
        sw = torch.rand(out_channels) * 0.2 + 0.05  # Random scales between 0.05 and 0.25
    else:
        sw = 0.1  # weight scale (scalar)
    sa = 0.05  # activation scale
    z = 3.0   # activation zero point
    
    print(f"\nInput shape: {A.shape}")
    print(f"Weight shape: {W.shape}")
    print(f"Bias shape: {B.shape}")
    print(f"\nQuantization parameters:")
    if per_channel_weights:
        print(f"  sw (weight scale per channel): {sw.tolist()}")
    else:
        print(f"  sw (weight scale): {sw}")
    print(f"  sa (activation scale): {sa}")
    print(f"  z (activation zero point): {z}")
    
    # Method 1: Direct computation - (sw*W) * (sa*A+z) + B
    print("\n" + "-" * 80)
    print("Method 1: Direct computation (sw*W) * (sa*A+z) + B")
    print("-" * 80)
    
    # Handle per-channel weight scaling
    if per_channel_weights:
        # sw has shape [out_channels], need to broadcast to [out_channels, in_channels, kH, kW]
        scaled_W = sw.view(out_channels, 1, 1, 1) * W
    else:
        scaled_W = sw * W
    
    affine_A = sa * A + z
    result1 = F.conv2d(affine_A, scaled_W, bias=B, padding=0)
    print(f"Result shape: {result1.shape}")
    
    # Method 2: Folded computation - sw * sa * (W * A) + B + sw*W*z
    print("\n" + "-" * 80)
    print("Method 2: Folded computation sw * sa * (W * A) + B_folded")
    print("-" * 80)
    
    # The key: compute the zero point contribution
    # When we convolve W with a constant z, we need to sum over the spatial and channel dimensions
    # This is equivalent to convolving W with a tensor of ones, then multiplying by z
    ones_like_A = torch.ones_like(A)
    zero_point_contribution = F.conv2d(ones_like_A, scaled_W, bias=None, padding=0) * z
    
    # Fold the zero point contribution into the bias
    B_folded = B.view(1, -1, 1, 1) + zero_point_contribution
    
    # Compute the result with folded bias
    # For per-channel weights, we need to scale the convolution output per channel
    conv_result = F.conv2d(A, W, bias=None, padding=0)
    if per_channel_weights:
        # Broadcast sw and sa to match conv_result shape
        result2 = (sw.view(1, out_channels, 1, 1) * sa) * conv_result + B_folded
    else:
        result2 = sw * sa * conv_result + B_folded
    
    print(f"Result shape: {result2.shape}")
    print(f"Zero point contribution shape: {zero_point_contribution.shape}")
    
    # Compare results
    print("\n" + "=" * 80)
    print("Comparison")
    print("=" * 80)
    
    max_diff = torch.max(torch.abs(result1 - result2)).item()
    mean_diff = torch.mean(torch.abs(result1 - result2)).item()
    
    print(f"\nMaximum absolute difference: {max_diff:.2e}")
    print(f"Mean absolute difference: {mean_diff:.2e}")
    
    if max_diff < 1e-5:
        print("\n✓ SUCCESS: The two methods produce identical results!")
        print("  The zero point can indeed be folded into the bias.")
    else:
        print("\n✗ FAILURE: The methods produce different results.")
    
    # Show sample values
    print(f"\nSample output values (first element):")
    print(f"  Method 1: {result1[0, 0, 0, 0].item():.6f}")
    print(f"  Method 2: {result2[0, 0, 0, 0].item():.6f}")
    print(f"  Difference: {(result1[0, 0, 0, 0] - result2[0, 0, 0, 0]).item():.2e}")
    
    return max_diff < 1e-5


def demonstrate_zero_point_folding_linear(per_channel_weights=False):
    """
    Demonstrates zero point folding for linear (fully connected) layers.
    This is simpler as there's no spatial convolution.
    
    Args:
        per_channel_weights: If True, uses per-channel weight scales instead of a scalar.
    """
    print("\n\n" + "=" * 80)
    if per_channel_weights:
        print("Zero Point Folding Demonstration for Linear Layer (Per-Channel Weight Scales)")
    else:
        print("Zero Point Folding Demonstration for Linear Layer (Scalar Weight Scale)")
    print("=" * 80)
    
    # Setup parameters
    batch_size = 4
    in_features = 10
    out_features = 5
    
    # Create random weights and activations
    torch.manual_seed(123)
    W = torch.randn(out_features, in_features)
    A = torch.randn(batch_size, in_features)
    B = torch.randn(out_features)
    
    # Quantization parameters
    if per_channel_weights:
        # Per-channel weight scales: one scale per output feature
        sw = torch.rand(out_features) * 0.3 + 0.1  # Random scales between 0.1 and 0.4
    else:
        sw = 0.2
    sa = 0.08
    z = -2.0
    
    print(f"\nInput shape: {A.shape}")
    print(f"Weight shape: {W.shape}")
    print(f"Bias shape: {B.shape}")
    print(f"\nQuantization parameters:")
    if per_channel_weights:
        print(f"  sw (weight scale per channel): {sw.tolist()}")
    else:
        print(f"  sw (weight scale): {sw}")
    print(f"  sa (activation scale): {sa}")
    print(f"  z (activation zero point): {z}")
    
    # Method 1: Direct computation
    print("\n" + "-" * 80)
    print("Method 1: Direct computation (sw*W) * (sa*A+z) + B")
    print("-" * 80)
    
    # Handle per-channel weight scaling
    if per_channel_weights:
        # sw has shape [out_features], need to broadcast to [out_features, in_features]
        scaled_W = sw.view(out_features, 1) * W
    else:
        scaled_W = sw * W
    
    result1 = F.linear(sa * A + z, scaled_W, B)
    print(f"Result shape: {result1.shape}")
    
    # Method 2: Folded computation
    print("\n" + "-" * 80)
    print("Method 2: Folded computation sw * sa * (W * A) + B_folded")
    print("-" * 80)
    
    # For linear layers: sw*W*z sums to sw * sum(W, dim=1) * z per output neuron
    # For per-channel: each output neuron has its own sw[i]
    if per_channel_weights:
        zero_point_contribution = sw * torch.sum(W, dim=1) * z
        B_folded = B + zero_point_contribution
        # Scale the linear output per output channel
        result2 = (sw.view(1, out_features) * sa) * F.linear(A, W, None) + B_folded.view(1, out_features)
    else:
        zero_point_contribution = sw * torch.sum(W, dim=1) * z
        B_folded = B + zero_point_contribution
        result2 = sw * sa * F.linear(A, W, None) + B_folded
    
    print(f"Result shape: {result2.shape}")
    print(f"Zero point contribution shape: {zero_point_contribution.shape}")
    
    # Compare results
    print("\n" + "=" * 80)
    print("Comparison")
    print("=" * 80)
    
    max_diff = torch.max(torch.abs(result1 - result2)).item()
    mean_diff = torch.mean(torch.abs(result1 - result2)).item()
    
    print(f"\nMaximum absolute difference: {max_diff:.2e}")
    print(f"Mean absolute difference: {mean_diff:.2e}")
    
    if max_diff < 1e-5:
        print("\n✓ SUCCESS: The two methods produce identical results!")
        print("  The zero point can indeed be folded into the bias.")
    else:
        print("\n✗ FAILURE: The methods produce different results.")
    
    # Show sample values
    print(f"\nSample output values (first element):")
    print(f"  Method 1: {result1[0, 0].item():.6f}")
    print(f"  Method 2: {result2[0, 0].item():.6f}")
    print(f"  Difference: {(result1[0, 0] - result2[0, 0]).item():.2e}")
    
    return max_diff < 1e-5


def explain_the_math():
    """
    Provides a detailed mathematical explanation of the zero point folding.
    """
    print("\n\n" + "=" * 80)
    print("Mathematical Explanation")
    print("=" * 80)
    
    explanation = """
The confusion arises from thinking about how convolution handles the scalar z.

Original equation (without folding):
    Y = (sw*W) * (sa*A + z) + B

Expanding the convolution:
    Y = sw*W * sa*A + sw*W * z + B
    Y = sw*sa*(W*A) + sw*W*z + B

The key insight for the term sw*W*z:
- W has shape [out_channels, in_channels, kH, kW]
- z is a scalar
- sw can be either a scalar or a per-channel tensor [out_channels]
- sw*W*z means each element of W is multiplied by sw*z

When we convolve this with the activation tensor A:
- For each output position, we compute a dot product over the receptive field
- The term sw*W*z contributes: sum over (in_channels × kH × kW) of sw*W[i,j,k]*z
- This is equivalent to: sw*z*sum(W) where sum is over the reduction dimensions

For a convolution at output position (b, c, h, w):
    Scalar sw:
        contribution = Σ(i,j,k) (sw*W[c,i,j,k]*z)
                     = sw*z * Σ(i,j,k) W[c,i,j,k]
    
    Per-channel sw:
        contribution = Σ(i,j,k) (sw[c]*W[c,i,j,k]*z)
                     = sw[c]*z * Σ(i,j,k) W[c,i,j,k]

This can be precomputed once and added to the bias, giving us:
    B_folded[c] = B[c] + sw[c]*z * Σ(i,j,k) W[c,i,j,k]
    
(where sw[c] is just sw if using scalar weight scales)

For implementation, we compute this by convolving W with a tensor of ones
(representing the constant z applied across all input positions), which gives
us the per-output-channel sum of weights, then multiply by sw*z.

Therefore, the transformation is valid for both scalar and per-channel weights:
    (sw*W) * (sa*A+z) + B = sw*sa*(W*A) + B + sw*W*z
                           = sw*sa*(W*A) + B_folded
"""
    
    print(explanation)


if __name__ == "__main__":
    print("\nLSQ+ Zero Point Folding Verification")
    print("=" * 80)
    print("\nThis program verifies the claim that for affine quantization:")
    print("  (sw*W) * (sa*A+z) + B = sw*sa*(W*A) + B + sw*W*z")
    print("\nWhere the zero point z can be folded into the bias term.")
    print("Tests both scalar and per-channel weight scales.")
    
    # Run demonstrations with scalar weight scales
    print("\n\n" + "#" * 80)
    print("# PART 1: SCALAR WEIGHT SCALES")
    print("#" * 80)
    success_conv_scalar = demonstrate_zero_point_folding_conv2d(per_channel_weights=False)
    success_linear_scalar = demonstrate_zero_point_folding_linear(per_channel_weights=False)
    
    # Run demonstrations with per-channel weight scales
    print("\n\n" + "#" * 80)
    print("# PART 2: PER-CHANNEL WEIGHT SCALES")
    print("#" * 80)
    success_conv_per_channel = demonstrate_zero_point_folding_conv2d(per_channel_weights=True)
    success_linear_per_channel = demonstrate_zero_point_folding_linear(per_channel_weights=True)
    
    # Show mathematical explanation
    explain_the_math()
    
    # Final summary
    print("\n" + "=" * 80)
    print("Final Summary")
    print("=" * 80)
    
    all_passed = (success_conv_scalar and success_linear_scalar and 
                  success_conv_per_channel and success_linear_per_channel)
    
    if all_passed:
        print("\n✓ ALL TESTS PASSED!")
        print("\nThe LSQ+ claim is verified for both scalar and per-channel weight scales:")
        print("  - Conv2D with scalar weight scales: ✓")
        print("  - Linear with scalar weight scales: ✓")
        print("  - Conv2D with per-channel weight scales: ✓")
        print("  - Linear with per-channel weight scales: ✓")
        print("\nThe zero point CAN be folded into the bias in all cases.")
        print("The key is understanding that sw*W*z represents the contribution from")
        print("convolving the scaled weights with the constant zero point value.")
    else:
        print("\n✗ SOME TESTS FAILED")
        print(f"  - Conv2D with scalar weight scales: {'✓' if success_conv_scalar else '✗'}")
        print(f"  - Linear with scalar weight scales: {'✓' if success_linear_scalar else '✗'}")
        print(f"  - Conv2D with per-channel weight scales: {'✓' if success_conv_per_channel else '✗'}")
        print(f"  - Linear with per-channel weight scales: {'✓' if success_linear_per_channel else '✗'}")
        print("\nPlease review the results above.")
    
    print("\n" + "=" * 80)
