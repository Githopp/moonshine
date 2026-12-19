//! The Vulkan instances Moonshine keeps for the whole process.
//!
//! Each session renders with ferriscope and encodes with pixelforge, and both
//! need a Vulkan instance. Creating them for every session makes the Vulkan
//! loader unload the driver after each session and load it again for the next
//! one. That costs a driver initialisation each time, and NVIDIA's driver does
//! not survive it: `libnvidia-tls.so` uses static TLS, which glibc does not give
//! back on unload, so after about 26 reloads `vkCreateInstance` fails with
//! `VK_ERROR_INCOMPATIBLE_DRIVER` (#265).
//!
//! So Moonshine creates one instance for each and keeps them. Each session still
//! gets devices of its own: the compositor creates its renderer, and the encoder
//! a new video context, on the shared instances. Destroying a session's devices
//! frees everything they held. The health checks use the same instances.
//!
//! The encoder's device is the GPU the compositor renders on. The compositor
//! renders into DMA-BUFs behind the render node that `compositor.gpu` names, and
//! the encoder imports them into its own device: a device on another GPU cannot
//! import their format modifiers. So the encoder creates its device on the
//! physical device behind that node, not on the first one Vulkan lists.

use std::ffi::{CStr, c_char};
use std::path::Path;
use std::sync::{Arc, Mutex, PoisonError};

use ash::vk;
use ash::vk::TaggedStructure;
use pixelforge::{Codec, VideoContext, VideoContextBuilder, VideoInstance};

/// The process-wide Vulkan instances. Cloning is cheap; clones share them.
///
/// Each instance is created on first use and then kept. A creation that fails
/// is not kept, so the next use tries again.
#[derive(Clone, Default)]
pub struct GpuContext {
	inner: Arc<Inner>,
}

#[derive(Default)]
struct Inner {
	compositor_instance: Mutex<Option<ferriscope::VulkanInstance>>,
	video_instance: Mutex<Option<VideoInstance>>,
	/// `compositor.gpu` from the config: the GPU the compositor renders on.
	///
	/// The encoder imports the compositor's frames as DMA-BUFs, so its device
	/// has to be the physical device behind this GPU's render node too. `None`
	/// leaves the choice to pixelforge, as on a machine with one GPU.
	render_gpu: Option<String>,
}

/// The settings of every video context (and of the instance they share).
fn video_builder() -> VideoContextBuilder {
	VideoContextBuilder::new().app_name("Moonshine")
}

impl GpuContext {
	/// `render_gpu` is `compositor.gpu` from the config: the GPU the compositor
	/// renders on, which the encoder's device must sit on too. `None` leaves the
	/// encoder's device to pixelforge.
	pub fn new(render_gpu: Option<String>) -> Self {
		Self {
			inner: Arc::new(Inner {
				render_gpu,
				..Inner::default()
			}),
		}
	}

	/// The Vulkan instance the compositors render with.
	pub fn compositor_instance(&self) -> Result<ferriscope::VulkanInstance, String> {
		let mut instance = self
			.inner
			.compositor_instance
			.lock()
			.unwrap_or_else(PoisonError::into_inner);
		if let Some(instance) = instance.as_ref() {
			return Ok(instance.clone());
		}
		let created = ferriscope::VulkanInstance::new().map_err(|e| e.to_string())?;
		tracing::debug!("Created the compositor's Vulkan instance.");
		Ok(instance.insert(created).clone())
	}

	/// A new video context, with a device of its own, on the shared instance.
	///
	/// Each stream gets its own: dropping it destroys the device and everything
	/// the device still holds.
	pub fn video_context(&self) -> Result<VideoContext, String> {
		let instance = {
			let mut instance = self.inner.video_instance.lock().unwrap_or_else(PoisonError::into_inner);
			match instance.as_ref() {
				Some(instance) => instance.clone(),
				None => {
					let created = video_builder().build_instance().map_err(|e| e.to_string())?;
					tracing::debug!("Created the encoder's Vulkan instance.");
					instance.insert(created).clone()
				},
			}
		};
		let picked = video_builder().build_on(&instance).map_err(|e| e.to_string())?;
		let node = match crate::healthcheck::find_render_node(&self.inner.render_gpu) {
			Ok(node) => node,
			Err(e) => {
				tracing::debug!(
					"Could not resolve the compositor's render node: {e}. The encoder keeps the device pixelforge \
					 picked."
				);
				return Ok(picked);
			},
		};
		let Some(target) = physical_device_for_node(&instance, &node) else {
			tracing::warn!(
				"No physical device of the encoder's Vulkan instance is the GPU behind {}, so the encoder keeps {}, \
				 the device pixelforge picked.",
				node.display(),
				device_name(instance.instance(), picked.physical_device())
			);
			return Ok(picked);
		};
		if picked.physical_device() == target {
			return Ok(picked);
		}
		let picked_name = device_name(instance.instance(), picked.physical_device());
		let target_name = device_name(instance.instance(), target);
		tracing::info!(
			"The encoder's first choice, {picked_name}, is not the GPU the compositor renders on ({}, \
			 {target_name}); creating the encoder's device on {target_name}.",
			node.display()
		);
		match adopt_on(&instance, target) {
			Ok(context) => {
				// The encoder needs one device, so the one it no longer uses is
				// destroyed here rather than at the end of the stream.
				drop(picked);
				Ok(context)
			},
			Err(e) => {
				tracing::warn!(
					"Could not create the encoder's device on {target_name}, so the encoder keeps \
					 {picked_name}: {e}."
				);
				Ok(picked)
			},
		}
	}
}

/// The physical device behind a DRM node, if the instance lists one.
///
/// A driver only reports its devices' nodes with `VK_EXT_physical_device_drm`,
/// so a device without the extension is not the node asked for, as far as this
/// can tell.
fn physical_device_for_node(instance: &VideoInstance, node: &Path) -> Option<vk::PhysicalDevice> {
	// `stat` follows symlinks, which the entries of `/dev/dri/by-path` are.
	let stat = rustix::fs::stat(node).ok()?;
	let major = rustix::fs::major(stat.st_rdev);
	let minor = rustix::fs::minor(stat.st_rdev);
	let vulkan = instance.instance();
	// SAFETY: `vulkan` is a live instance; the call reads its device list and
	// fills a vector of plain handles.
	let devices = unsafe { vulkan.enumerate_physical_devices() }.ok()?;
	devices.into_iter().find(|&physical_device| {
		// SAFETY: `physical_device` comes from `vulkan`, and the call fills a
		// vector of plain extension properties.
		let extensions = match unsafe { vulkan.enumerate_device_extension_properties(physical_device) } {
			Ok(extensions) => extensions,
			Err(_) => return false,
		};
		let has_drm = extensions.iter().any(|extension| {
			// SAFETY: the driver fills `extension_name` with a NUL-terminated string.
			let name = unsafe { CStr::from_ptr(extension.extension_name.as_ptr()) };
			name == ash::ext::physical_device_drm::NAME
		});
		if !has_drm {
			return false;
		}
		let mut drm = vk::PhysicalDeviceDrmPropertiesEXT::default();
		let mut properties = vk::PhysicalDeviceProperties2::default().push(&mut drm);
		// SAFETY: `physical_device` comes from `vulkan`, and the chain of
		// `properties` holds `drm` only.
		unsafe { vulkan.get_physical_device_properties2(physical_device, &mut properties) };
		drm_node_matches(&drm, major, minor)
	})
}

/// Whether DRM properties name the device `major`:`minor`, as a render or a
/// primary node.
///
/// The properties report both of a GPU's nodes in `i64` fields, so the
/// comparison widens the node's numbers rather than narrowing theirs.
fn drm_node_matches(props: &vk::PhysicalDeviceDrmPropertiesEXT<'_>, major: u32, minor: u32) -> bool {
	let render =
		props.has_render != 0 && props.render_major == i64::from(major) && props.render_minor == i64::from(minor);
	let primary =
		props.has_primary != 0 && props.primary_major == i64::from(major) && props.primary_minor == i64::from(minor);
	render || primary
}

/// The name a physical device reports, for log messages.
fn device_name(instance: &ash::Instance, physical_device: vk::PhysicalDevice) -> String {
	// SAFETY: `physical_device` belongs to `instance`.
	let properties = unsafe { instance.get_physical_device_properties(physical_device) };
	properties
		.device_name_as_c_str()
		.map(|name| name.to_string_lossy().into_owned())
		.unwrap_or_default()
}

/// Keeps an adopted device alive for the context that borrows it.
///
/// `VideoContextBuilder::build_from_existing` borrows the device and the
/// instance, and destroys neither: this owner does, after the context has
/// released everything on the device. The instance is held for the same reason,
/// since a device cannot outlive it.
struct DeviceOwner {
	_instance: VideoInstance,
	device: ash::Device,
}

impl Drop for DeviceOwner {
	fn drop(&mut self) {
		// SAFETY: the context that borrowed the device is gone by now, so no
		// submission of ours is left when the device is destroyed.
		unsafe {
			let _ = self.device.device_wait_idle();
			self.device.destroy_device(None);
		}
	}
}

/// The codecs the encoder can encode with, which an adopted device is probed for.
const ENCODE_CODECS: [Codec; 3] = [Codec::H264, Codec::H265, Codec::AV1];

/// A video context on `physical_device`, with a device created here.
///
/// The adopt API wants the codecs up front and refuses a device that lacks one
/// of them, so the codecs the GPU supports are probed first, and only those are
/// asked for.
fn adopt_on(instance: &VideoInstance, physical_device: vk::PhysicalDevice) -> Result<VideoContext, String> {
	let entry = instance.entry();
	let vulkan = instance.instance();
	let codecs: Vec<Codec> = ENCODE_CODECS
		.into_iter()
		.filter(|&codec| {
			video_builder()
				.require_encode(codec)
				.device_requirements(entry, vulkan, physical_device)
				.is_ok()
		})
		.collect();
	let pyrowave = video_builder()
		.require_pyrowave()
		.device_requirements(entry, vulkan, physical_device)
		.is_ok();
	if codecs.is_empty() && !pyrowave {
		return Err("it supports neither H.264, H.265 nor AV1 encoding nor PyroWave".to_string());
	}
	let mut builder = video_builder();
	for codec in &codecs {
		builder = builder.require_encode(*codec);
	}
	if pyrowave {
		builder = builder.require_pyrowave();
	}
	let requirements = builder
		.device_requirements(entry, vulkan, physical_device)
		.map_err(|e| e.to_string())?;

	// One queue of each family, as pixelforge creates them for a device of its
	// own.
	let priorities = [1.0f32];
	let queue_create_infos: Vec<vk::DeviceQueueCreateInfo<'_>> = requirements
		.queue_families
		.iter()
		.map(|&family| {
			vk::DeviceQueueCreateInfo::default()
				.queue_family_index(family)
				.queue_priorities(&priorities)
		})
		.collect();
	let extension_names: Vec<*const c_char> = requirements.extensions.iter().map(|name| name.as_ptr()).collect();

	// Each feature struct is chained only when pixelforge asked for it: a bit the
	// device was not created with must not be declared, and one pixelforge
	// relies on must be.
	let wanted = requirements.features;
	let core = vk::PhysicalDeviceFeatures::default()
		.shader_int16(wanted.shader_int16)
		.shader_storage_image_write_without_format(wanted.shader_storage_image_write_without_format);
	let mut synchronization2 =
		vk::PhysicalDeviceSynchronization2Features::default().synchronization2(wanted.synchronization2);
	let mut timeline_semaphore =
		vk::PhysicalDeviceTimelineSemaphoreFeatures::default().timeline_semaphore(wanted.timeline_semaphore);
	let mut sampler_ycbcr_conversion = vk::PhysicalDeviceSamplerYcbcrConversionFeatures::default()
		.sampler_ycbcr_conversion(wanted.sampler_ycbcr_conversion);
	let mut ycbcr_2plane_444 = vk::PhysicalDeviceYcbcr2Plane444FormatsFeaturesEXT::default()
		.ycbcr2plane444_formats(wanted.ycbcr_2plane_444_formats);
	let mut video_encode_av1 =
		vk::PhysicalDeviceVideoEncodeAV1FeaturesKHR::default().video_encode_av1(wanted.video_encode_av1);
	let mut rgb_conversion = vk::PhysicalDeviceVideoEncodeRgbConversionFeaturesVALVE::default()
		.video_encode_rgb_conversion(wanted.video_encode_rgb_conversion);
	let mut shader_float16 =
		vk::PhysicalDeviceShaderFloat16Int8Features::default().shader_float16(wanted.shader_float16);
	let mut storage_buffer8_bit =
		vk::PhysicalDevice8BitStorageFeatures::default().storage_buffer8_bit_access(wanted.storage_buffer8_bit_access);
	let mut storage_buffer16_bit = vk::PhysicalDevice16BitStorageFeatures::default()
		.storage_buffer16_bit_access(wanted.storage_buffer16_bit_access);
	let mut subgroup_size_control = vk::PhysicalDeviceSubgroupSizeControlFeatures::default()
		.subgroup_size_control(wanted.subgroup_size_control)
		.compute_full_subgroups(wanted.compute_full_subgroups);

	let mut create_info = vk::DeviceCreateInfo::default()
		.queue_create_infos(&queue_create_infos)
		.enabled_extension_names(&extension_names)
		.enabled_features(&core);
	if wanted.synchronization2 {
		create_info = create_info.push(&mut synchronization2);
	}
	if wanted.timeline_semaphore {
		create_info = create_info.push(&mut timeline_semaphore);
	}
	if wanted.sampler_ycbcr_conversion {
		create_info = create_info.push(&mut sampler_ycbcr_conversion);
	}
	if wanted.ycbcr_2plane_444_formats {
		create_info = create_info.push(&mut ycbcr_2plane_444);
	}
	if wanted.video_encode_av1 {
		create_info = create_info.push(&mut video_encode_av1);
	}
	if wanted.video_encode_rgb_conversion {
		create_info = create_info.push(&mut rgb_conversion);
	}
	if wanted.shader_float16 {
		create_info = create_info.push(&mut shader_float16);
	}
	if wanted.storage_buffer8_bit_access {
		create_info = create_info.push(&mut storage_buffer8_bit);
	}
	if wanted.storage_buffer16_bit_access {
		create_info = create_info.push(&mut storage_buffer16_bit);
	}
	if wanted.subgroup_size_control || wanted.compute_full_subgroups {
		create_info = create_info.push(&mut subgroup_size_control);
	}

	// SAFETY: `physical_device` belongs to `vulkan`, and every extension name
	// and chained struct in `create_info` outlives the call.
	let device = unsafe { vulkan.create_device(physical_device, &create_info, None) }
		.map_err(|e| format!("vkCreateDevice failed: {e}"))?;
	// The context borrows the device and destroys nothing, so the owner keeps it
	// alive and destroys it. A failed build drops the builder, and the device
	// with it.
	let owner = DeviceOwner {
		_instance: instance.clone(),
		device: device.clone(),
	};
	builder
		.with_device_owner(owner)
		.build_from_existing(entry.clone(), vulkan.clone(), physical_device, device)
		.map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
	use super::drm_node_matches;
	use ash::vk;

	fn drm(has_render: bool, render_minor: i64) -> vk::PhysicalDeviceDrmPropertiesEXT<'static> {
		vk::PhysicalDeviceDrmPropertiesEXT::default()
			.has_render(has_render)
			.render_major(226)
			.render_minor(render_minor)
	}

	#[test]
	fn a_render_node_match_names_the_device() {
		assert!(drm_node_matches(&drm(true, 128), 226, 128));
	}

	#[test]
	fn a_primary_node_match_names_the_device() {
		let props = vk::PhysicalDeviceDrmPropertiesEXT::default()
			.has_primary(true)
			.primary_major(0)
			.primary_minor(2);
		assert!(drm_node_matches(&props, 0, 2));
	}

	#[test]
	fn a_device_without_a_render_node_matches_nothing() {
		assert!(!drm_node_matches(&drm(false, 128), 226, 128));
	}

	#[test]
	fn another_minor_is_another_device() {
		assert!(!drm_node_matches(&drm(true, 129), 226, 128));
	}
}
